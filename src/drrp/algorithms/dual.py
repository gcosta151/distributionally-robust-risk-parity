"""DRRP as a single convex program: the dualized min-min reformulation.

Following Costa & Iyengar (2023, Apps. B-D) and the robust counterpart of Costa & Kwon
(2022, Sec. 3.3, Eq. 28), the minimax problem

    min_{y > 0} max_{p in U} 0.5 y' Sigma(p) y - kappa sum ln y

is recast in three steps:
    1. Var_p(R y) = min_c sum_j p_j (r_j'y - c)^2                (variance linearization)
    2. max_p min_c = min_c max_p                                  (minimax theorem)
    3. max_{p in U} sum_j p_j l_j = min_{lam >= 0, xi} xi + d lam + (1/T) sum_j lam phi*((l_j - xi)/lam)

giving the jointly convex problem

    min_{y > 0, c, lam >= 0, xi}  0.5 [xi + d lam + (1/T) sum_j lam phi*((l_j - xi)/lam)] - kappa sum ln y,
    l_j >= (r_j'y - c)^2,

solved by one call to a conic solver. Conic forms of the perspective lam phi*(./lam), with
this package's divergence conventions (H and TV carry a 1/2 factor, so Costa & Iyengar's
App. D applies with delta = 2d):

    H    phi*(s) = s / (1 - 2s)            rotated second-order cones (App. D.1)
    TV   phi*(s) = max(s, -1/2), s <= 1/2  linear constraints (App. D.2)
    KL   phi*(s) = exp(s - 1)              exponential cones
    JS   phi*(s) = -1/2 ln(2 - e^{2s})     two exponential cones: e^{2x/lam} + e^{-2w/lam} <= 2
    SKL  phi* = inf-convolution of 1/2 e^{2s - 1} and -1/2 - 1/2 ln(-2s): exp cone + rel_entr

Worst-case distribution: by the KKT conditions the multiplier of l_j >= (r_j'y - c)^2
equals d(objective)/d(l_j) = 0.5 q_j (phi*)'(.) = 0.5 p*_j, so p* = 2 x (dual values). It
comes from the same solve and, for non-strictly convex divergences (TV), selects the
saddle-point distribution among possibly many maximizers.

Polish: conic solvers stop at a duality-gap tolerance, which leaves an O(sqrt(gap)) error
in y and hence risk contributions that are equal only to about 1e-4 (the barrier
term makes y sensitive to the square root of the solver's gap). With polish=True the final portfolio is RP(Sigma(p*)),
solved with the Newton-polished log-barrier solver, so risk contributions are equal to
machine precision under the recovered worst-case covariance. A guard rejects the polish
if it moves the weights by more than polish_tol (the conic weights are then returned and
the event is recorded).

Numerics: returns are rescaled by their average volatility (weights are scale invariant).
The problem is rebuilt with the window's data as constants at every solve: making the
T x n return matrix a CVXPY parameter (DPP) forces CVXPY to build a large parameter-to-
coefficient mapping, which was slower and exhausted memory at n = 200, T = 400. If the
primary solver fails, the attempts in `solver_attempts` are tried in order (by default
Clarabel without equilibration, which helps for large T, then SCS); the attempt used is
recorded.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd

from drrp.algorithms.common import scenario_moments
from drrp.algorithms.diagnostics import saddle_point_gap
from drrp.ambiguity.divergences import Divergence, DivergenceType, get_divergence
from drrp.ambiguity.sets import AmbiguitySet
from drrp.core.risk import risk_contribution_cv
from drrp.optimizers.base import AllocationProblem, OptimizationError, Optimizer
from drrp.optimizers.risk_parity import NominalRiskParity

logger = logging.getLogger(__name__)

_ACCEPTED = (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)

DEFAULT_SOLVER_ATTEMPTS: tuple[tuple[str, dict[str, Any]], ...] = (
    (cp.CLARABEL, {}),
    (cp.CLARABEL, {"equilibrate_enable": False}),
    (cp.SCS, {"eps": 1e-8, "max_iters": 200_000}),
)


@dataclass
class _DualModel:
    """CVXPY model of the min-min problem for one estimation window."""

    problem: cp.Problem
    y: cp.Variable
    epigraph: cp.Constraint


def _dual_terms(
    key: str, ell: cp.Variable, xi: cp.Variable, lam: cp.Variable, radius: float, T: int
) -> tuple[cp.Expression, list[cp.Constraint]]:
    """Return (dual objective of max_{p in U} sum p_j l_j, constraints) for a divergence."""
    ones = np.ones(T)
    if key == "H":
        beta = cp.Variable(T, nonneg=True)
        tau = cp.Variable(T, nonneg=True)
        cons = [
            xi + lam >= ell + tau,
            cp.SOC(
                beta + tau, cp.vstack([2 * lam * ones, beta - tau]), axis=0
            ),  # beta tau >= lam^2
        ]
        return xi + 2 * radius * lam - lam + cp.sum(beta) / T, cons
    if key == "TV":
        beta = cp.Variable(T)
        cons = [beta >= -lam, beta >= ell - xi, lam >= ell - xi]
        return xi + 2 * radius * lam + cp.sum(beta) / T, cons
    if key == "KL":
        w = cp.Variable(T)
        cons = [cp.constraints.ExpCone(ell - xi - lam, lam * ones, w)]
        return xi + radius * lam + cp.sum(w) / T, cons
    if key == "JS":
        w, a, b = cp.Variable(T), cp.Variable(T), cp.Variable(T)
        cons = [
            cp.constraints.ExpCone(2 * (ell - xi), lam * ones, a),
            cp.constraints.ExpCone(-2 * w, lam * ones, b),
            a + b <= 2 * lam,
        ]
        return xi + radius * lam + cp.sum(w) / T, cons
    if key == "SKL":
        a, x2 = cp.Variable(T), cp.Variable(T)
        cons = [cp.constraints.ExpCone(2 * (ell - xi - x2) - lam, lam * ones, a)]
        w = 0.5 * a - lam / 2 + 0.5 * cp.rel_entr(lam * ones, -2 * x2)
        return xi + radius * lam + cp.sum(w) / T, cons
    raise KeyError(f"No dual reformulation for divergence {key!r}.")


def build_dual_problem(key: str, returns: np.ndarray, radius: float, kappa: float) -> _DualModel:
    """Build the min-min problem for one estimation window.

    Args:
        key: Divergence key ("KL", "SKL", "JS", "H", "TV").
        returns: Scenario matrix (T x n), already rescaled to O(1) entries.
        radius: Ambiguity radius d.
        kappa: Log-barrier weight.

    Returns:
        _DualModel with the problem, the proxy variable y and the epigraph constraint
        whose multipliers give p* / 2.
    """
    T, n = returns.shape
    y = cp.Variable(n, name="y")
    c = cp.Variable(name="c")
    lam = cp.Variable(nonneg=True, name="lam")
    xi = cp.Variable(name="xi")
    ell = cp.Variable(T, name="ell")
    epigraph = cp.square(returns @ y - c) <= ell
    dual, cons = _dual_terms(key, ell, xi, lam, radius, T)
    problem = cp.Problem(cp.Minimize(0.5 * dual - kappa * cp.sum(cp.log(y))), [epigraph, *cons])
    return _DualModel(problem, y, epigraph)


class DualDRRP(Optimizer):
    """Distributionally robust risk parity via the dualized min-min conic program.

    Args:
        divergence: A DivergenceType (e.g. DivergenceType.HELLINGER) or its string value
            ("KL", "SKL", "JS", "H", "TV").
        omega: Degree of robustness in [0, 1]; radius d = omega**power * B(T) (distLim).
        kappa: Log-barrier weight (normalized weights do not depend on it).
        polish: If True, return RP(Sigma(p*)) with the dual-recovered p* (exact ERC).
        polish_tol: Maximum accepted max-abs weight change from polishing.
        solver_attempts: Ordered (solver, options) pairs tried until one succeeds.
        compute_gap: If True, report the saddle-point gap of p* (one extra conic solve).
        diagnostics: If True, also solve the nominal RP problem to report the nominal
            variance (one extra RP solve). Disable for timing benchmarks.
        name: Display name; defaults to "Dual_<div>_<omega>".
    """

    algorithm = "Dual"

    def __init__(
        self,
        divergence: DivergenceType | str | Divergence = DivergenceType.JENSEN_SHANNON,
        omega: float = 0.3,
        kappa: float = 1.0,
        polish: bool = True,
        polish_tol: float = 1e-3,
        solver_attempts: tuple[tuple[str, dict[str, Any]], ...] = DEFAULT_SOLVER_ATTEMPTS,
        compute_gap: bool = False,
        diagnostics: bool = True,
        name: str | None = None,
    ) -> None:
        div = get_divergence(divergence)
        if not 0.0 <= omega <= 1.0:
            raise ValueError(f"omega must lie in [0, 1], got {omega}.")
        if not kappa > 0:
            raise ValueError(f"kappa must be positive, got {kappa}.")
        if not solver_attempts:
            raise ValueError("solver_attempts must contain at least one (solver, options) pair.")
        self.divergence = div
        self.omega = float(omega)
        self.kappa = float(kappa)
        self.polish = bool(polish)
        self.polish_tol = float(polish_tol)
        self.solver_attempts = tuple((s, dict(o)) for s, o in solver_attempts)
        self.compute_gap = bool(compute_gap)
        self.diagnostics = bool(diagnostics)
        self.rp = NominalRiskParity(kappa=self.kappa)
        self._sets: dict[int, AmbiguitySet] = {}
        super().__init__(name or f"Dual_{div.key}_{self.omega:.2f}")
        self.params = {
            "algorithm": self.algorithm,
            "divergence": div.key,
            "omega": self.omega,
            "kappa": self.kappa,
            "polish": self.polish,
            "polish_tol": self.polish_tol,
            "solvers": [s for s, _ in self.solver_attempts],
        }

    def ambiguity_set(self, n_scenarios: int) -> AmbiguitySet:
        """Return (and cache) the ambiguity set for T scenarios."""
        if n_scenarios not in self._sets:
            self._sets[n_scenarios] = AmbiguitySet(self.divergence, self.omega, n_scenarios)
        return self._sets[n_scenarios]

    def _solve_conic(
        self, scaled_returns: np.ndarray, radius: float
    ) -> tuple[_DualModel, int, str]:
        """Try the configured solvers in order; return (model, attempt index, status).

        A fresh CVXPY problem is built for every attempt: re-solving the same Problem
        object can reuse cached solver state (including settings) from a failed attempt.
        """
        for attempt, (solver, options) in enumerate(self.solver_attempts):
            model = build_dual_problem(self.divergence.key, scaled_returns, radius, self.kappa)
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Solution may be inaccurate")
                    model.problem.solve(solver=solver, **options)
            except cp.error.SolverError:
                continue
            if model.problem.status in _ACCEPTED and model.y.value is not None:
                return model, attempt, str(model.problem.status)
        raise OptimizationError(
            f"{self.name}: all solver attempts failed ({[s for s, _ in self.solver_attempts]})."
        )

    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        t_start = time.perf_counter()
        X = problem.returns
        R = X.to_numpy(dtype=float)
        T, n = R.shape
        assets = X.columns
        amb = self.ambiguity_set(T)
        nominal_variance = np.nan
        if amb.radius == 0.0 or self.diagnostics:
            _, sigma_nom = scenario_moments(R, amb.nominal)
            nominal = self.rp.solve_covariance(
                pd.DataFrame(sigma_nom, index=assets, columns=assets)
            )
            nominal_variance = float(nominal.weights @ sigma_nom @ nominal.weights)
            if amb.radius == 0.0:
                return nominal.weights, {
                    "status": "optimal",
                    "iterations": 0,
                    "converged": True,
                    "radius": 0.0,
                }

        scale = float(np.sqrt(np.mean(R.var(axis=0))))
        if not scale > 0:
            raise OptimizationError(f"{self.name}: returns have zero variance.")
        t_conic = time.perf_counter()
        model, attempt, status = self._solve_conic(R / scale, amb.radius)
        conic_time = time.perf_counter() - t_conic

        y = np.asarray(model.y.value, dtype=float)
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            raise OptimizationError(f"{self.name}: conic solution has non-positive entries.")
        x_conic = pd.Series(y / y.sum(), index=assets)
        p = np.clip(2.0 * np.asarray(model.epigraph.dual_value, dtype=float).ravel(), 0.0, None)
        if not p.sum() > 0:
            raise OptimizationError(f"{self.name}: could not recover the worst-case distribution.")
        p_mass = float(p.sum())
        p = p / p_mass
        _, sigma_p = scenario_moments(R, p)
        sigma_df = pd.DataFrame(sigma_p, index=assets, columns=assets)
        conic_cv = risk_contribution_cv(x_conic, sigma_df)

        weights, polish_change, polish_accepted = x_conic, 0.0, False
        if self.polish:
            polished = self.rp.solve_covariance(sigma_df).weights
            polish_change = float((polished - x_conic).abs().max())
            if polish_change <= self.polish_tol:
                weights, polish_accepted = polished, True
            else:
                logger.warning(
                    "%s: polish rejected (max weight change %.2e > %.0e); returning conic weights.",
                    self.name,
                    polish_change,
                    self.polish_tol,
                )

        stats = model.problem.solver_stats
        info: dict[str, Any] = {
            "status": status,
            "converged": status == cp.OPTIMAL,
            "iterations": stats.num_iters,
            "solver": self.solver_attempts[attempt][0],
            "solver_attempt": attempt,
            "conic_time": conic_time,
            "radius": amb.radius,
            "divergence_value": amb.distance(p),
            "dual_mass": p_mass,
            "worst_case_variance": float(weights @ sigma_p @ weights),
            "nominal_variance": nominal_variance,
            "conic_erc_cv": conic_cv,
            "erc_cv_worst_case": risk_contribution_cv(weights, sigma_df),
            "polish_accepted": polish_accepted,
            "polish_weight_change": polish_change,
            "runtime": time.perf_counter() - t_start,
            "p": p,
        }
        if self.compute_gap:
            gap = saddle_point_gap(X, amb, p, self.kappa)
            info.update(saddle_gap=gap["gap"], saddle_gap_rel=gap["relative_gap"])
        return weights, info
