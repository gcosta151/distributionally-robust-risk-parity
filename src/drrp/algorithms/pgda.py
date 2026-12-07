"""PGDA: projected gradient descent-ascent (Algorithm 1).

Faithful port of `PGDA_GLL` in the original OptMod2.jl. Each iteration takes a
projected Barzilai-Borwein descent step in the proxy portfolio y (projection onto
y >= floor) and a projected BB ascent step in p (projection onto the ambiguity set),
each with a GLL non-monotone line search.

Behaviour reproduced from the Julia code (see plan.md, Sec. 1.1):
    * y is initialized at y0 * 1 (y0 = 7) with initial steps alpha0 = 30, gamma0 = 0.1;
    * the projection onto R^n_+ clips at 0.05 (not at a tiny positive value);
    * the p-step uses return scenarios pi computed from y *before* the y-update, while
      its line search evaluates f with the *updated* y (the log term is constant in p);
    * GLL memories are initialized to -inf (descent: Armijo vs. the current value until
      full; ascent: no effective test until full);
    * convergence is checked only after 15 iterations; the y iterate is discarded and
      the returned portfolio is RP(Sigma_k) at the last p used.

Implementation differences that do not change the iterates: CVXPY/Clarabel for the
RP and projection subproblems; Omega = pi pi' is never formed. Safeguards added:
omega = 0 returns the nominal portfolio, zero steps count as convergence, and line
searches are capped at max_backtracks.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from drrp.algorithms.common import (
    DRRPRun,
    GLLMemory,
    Preset,
    barzilai_borwein,
    grad_p,
    grad_y,
    objective_p_form,
    objective_y_form,
    resolve_preset,
    scenario_moments,
)
from drrp.algorithms.diagnostics import saddle_point_gap
from drrp.ambiguity.divergences import Divergence, DivergenceType, get_divergence
from drrp.ambiguity.sets import AmbiguitySet
from drrp.core.risk import risk_contribution_cv
from drrp.optimizers.base import AllocationProblem, OptimizationError, Optimizer
from drrp.optimizers.risk_parity import NominalRiskParity

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PGDASettings:
    """Tuning parameters of PGDA.

    Args:
        y0: Initial proxy portfolio value (y = y0 * 1).
        alpha0: Initial descent step size.
        gamma0: Initial ascent step size.
        beta: GLL sufficient-decrease/increase constant.
        memory: GLL memory length m (both directions).
        tau: Line-search shrink factor.
        tol: Tolerance on ||p_{k+1} - p_k|| / ||p_k||.
        min_iter: Convergence is checked only for iterations k > min_iter.
        max_iter: Maximum number of iterations.
        y_floor: Lower bound used by the projection onto R^n_+.
        max_backtracks: Safeguard on line-search reductions per iteration.
    """

    y0: float = 7.0
    alpha0: float = 30.0
    gamma0: float = 0.1
    beta: float = 1e-3
    memory: int = 20
    tau: float = 0.9
    tol: float = 5e-4
    min_iter: int = 15
    max_iter: int = 1000
    y_floor: float = 0.05
    max_backtracks: int = 500

    @classmethod
    def julia(cls) -> PGDASettings:
        """Defaults of the original Julia code (OptMod2.jl)."""
        return cls()

    @classmethod
    def paper(cls) -> PGDASettings:
        """Parameters stated in Sec. 4.1 (beta, m, tolerance); others as in the code."""
        return cls(beta=1e-6, memory=10, tol=1e-4)

    @classmethod
    def from_preset(cls, preset: Preset | str) -> PGDASettings:
        """Return settings for Preset.JULIA ("julia") or Preset.PAPER ("paper")."""
        presets = {Preset.JULIA: cls.julia, Preset.PAPER: cls.paper}
        return presets[resolve_preset(preset)]()


class PGDA(Optimizer):
    """Distributionally robust risk parity via PGDA (Algorithm 1).

    Args:
        divergence: A DivergenceType (e.g. DivergenceType.HELLINGER) or its string value
            ("KL", "SKL", "JS", "H", "TV").
        omega: Degree of robustness in [0, 1].
        preset: Preset.JULIA ("julia", original code defaults) or Preset.PAPER ("paper",
            Sec. 4.1); ignored if settings is given.
        settings: Explicit PGDASettings.
        kappa: Log-barrier weight (1 in the original code).
        compute_gap: If True, report the saddle-point gap of the final iterate.
        name: Display name; defaults to "PGDA_<div>_<omega>".
    """

    algorithm = "PGDA"

    def __init__(
        self,
        divergence: DivergenceType | str | Divergence = DivergenceType.JENSEN_SHANNON,
        omega: float = 0.3,
        preset: Preset | str = Preset.JULIA,
        settings: PGDASettings | None = None,
        kappa: float = 1.0,
        compute_gap: bool = False,
        name: str | None = None,
    ) -> None:
        div = get_divergence(divergence)
        if not 0.0 <= omega <= 1.0:
            raise ValueError(f"omega must lie in [0, 1], got {omega}.")
        self.divergence = div
        self.omega = float(omega)
        self.settings = settings if settings is not None else PGDASettings.from_preset(preset)
        self.preset = resolve_preset(preset).value if settings is None else "custom"
        self.kappa = float(kappa)
        self.compute_gap = bool(compute_gap)
        self.rp = NominalRiskParity(kappa=self.kappa)
        self._sets: dict[int, AmbiguitySet] = {}
        super().__init__(name or f"PGDA_{div.key}_{self.omega:.2f}")
        self.params = {
            "algorithm": self.algorithm,
            "divergence": div.key,
            "omega": self.omega,
            "preset": self.preset,
            "kappa": self.kappa,
            **asdict(self.settings),
        }

    def ambiguity_set(self, n_scenarios: int) -> AmbiguitySet:
        """Return (and cache) the ambiguity set for T scenarios."""
        if n_scenarios not in self._sets:
            self._sets[n_scenarios] = AmbiguitySet(self.divergence, self.omega, n_scenarios)
        return self._sets[n_scenarios]

    def _rp(self, sigma: np.ndarray, assets: pd.Index):
        return self.rp.solve_covariance(pd.DataFrame(sigma, index=assets, columns=assets))

    def _check_backtracks(self, count: int, k: int) -> None:
        """Raise if a line search exceeds the backtracking safeguard."""
        if count > self.settings.max_backtracks:
            raise OptimizationError(f"{self.name}: line search failed at iteration {k}.")

    def run(self, returns: pd.DataFrame) -> DRRPRun:
        """Run PGDA on a scenario matrix.

        Args:
            returns: Scenario matrix (T x n), rows = scenarios, columns = assets.

        Returns:
            DRRPRun with the DRRP portfolio, adversarial distribution and history.

        Raises:
            OptimizationError: If a subproblem fails or a line search breaks down.
        """
        cfg = self.settings
        kappa = self.kappa
        assets = returns.columns
        R = returns.to_numpy(dtype=float)
        T, n = R.shape
        amb = self.ambiguity_set(T)
        q = amb.nominal
        fallbacks_start = amb.fallback_count
        t_start = time.perf_counter()

        _, sigma_nom = scenario_moments(R, q)
        nominal = self._rp(sigma_nom, assets)
        sig_nom_df = pd.DataFrame(sigma_nom, index=assets, columns=assets)
        if amb.radius == 0.0:
            return DRRPRun(
                nominal.weights,
                nominal.proxy,
                q,
                sig_nom_df,
                sig_nom_df,
                nominal.weights,
                0,
                True,
                pd.DataFrame(),
                {"radius": 0.0, "divergence_value": 0.0},
            )

        p_k = q.copy()
        y_k = np.full(n, cfg.y0)
        alpha, gamma = cfg.alpha0, cfg.gamma0
        mem_p, mem_y = GLLMemory(cfg.memory), GLLMemory(cfg.memory)
        y_old = p_old = g_y = g_p = None
        sigma_k = sigma_nom
        rel_change = np.nan
        converged = False
        rows: list[dict[str, Any]] = []
        k = 0
        for k in range(1, cfg.max_iter + 1):
            _, sigma_k = scenario_moments(R, p_k)

            # ---- descent step in y
            if k == 1:
                g_y = grad_y(sigma_k, y_k, kappa)
            else:
                g_y_old = g_y
                g_y = grad_y(sigma_k, y_k, kappa)
                dy = y_k - y_old
                alpha = barzilai_borwein(dy, g_y - g_y_old) if np.any(dy) else alpha
            pi_k = R @ y_k  # scenarios from y before the update (as in the original)
            mem_y.push(objective_y_form(sigma_k, y_k, kappa))
            y_old = y_k
            d_y = np.maximum(y_k - alpha * g_y, cfg.y_floor) - y_k
            slope_y = float(d_y @ g_y)
            eta_y, bt_y = 1.0, 0
            if k > 1:
                f_ref = mem_y.max()
                while (
                    objective_y_form(sigma_k, y_k + eta_y * d_y, kappa) - f_ref
                    > cfg.beta * eta_y * slope_y
                ):
                    eta_y *= cfg.tau
                    bt_y += 1
                    self._check_backtracks(bt_y, k)
            y_k = y_k + eta_y * d_y

            # ---- ascent step in p
            if k == 1:
                g_p = grad_p(pi_k, p_k)
            else:
                g_p_old = g_p
                g_p = grad_p(pi_k, p_k)
                dp = p_k - p_old
                if not np.any(dp):
                    converged, rel_change = True, 0.0
                    break
                gamma = barzilai_borwein(dp, g_p - g_p_old)
            mem_p.push(objective_p_form(p_k, y_k, pi_k, kappa))
            p_old = p_k
            h_k = amb.project(p_k + gamma * g_p) - p_k
            slope_p = float(h_k @ g_p)
            eta_p, bt_p = 1.0, 0
            if k > 1:
                f_ref = mem_p.min()
                while (
                    objective_p_form(p_k + eta_p * h_k, y_k, pi_k, kappa) - f_ref
                    < cfg.beta * eta_p * slope_p
                ):
                    eta_p *= cfg.tau
                    bt_p += 1
                    self._check_backtracks(bt_p, k)
            p_k = p_k + eta_p * h_k

            rel_change = float(np.linalg.norm(p_k - p_old) / np.linalg.norm(p_old))
            rows.append(
                {
                    "iteration": k,
                    "objective": mem_p.values[0],
                    "alpha": alpha,
                    "gamma": gamma,
                    "eta_y": eta_y,
                    "eta_p": eta_p,
                    "backtracks": bt_y + bt_p,
                    "rel_change": rel_change,
                }
            )
            if k > cfg.min_iter and rel_change < cfg.tol:
                converged = True
                break
        else:
            logger.warning("%s ran out of iterations (%d).", self.name, cfg.max_iter)

        x_iter = pd.Series(y_k / y_k.sum(), index=assets)
        sigma_df = pd.DataFrame(sigma_k, index=assets, columns=assets)
        iterate_cv = risk_contribution_cv(x_iter, sigma_df)
        if iterate_cv > 0.01:
            logger.info("%s: y-iterate CV %.4f before the final RP solve.", self.name, iterate_cv)
        final = self._rp(sigma_k, assets)
        info = {
            "radius": amb.radius,
            "divergence_value": amb.distance(p_k),
            "projection_fallbacks": amb.fallback_count - fallbacks_start,
            "worst_case_variance": float(final.weights @ sigma_k @ final.weights),
            "nominal_variance": float(nominal.weights @ sigma_nom @ nominal.weights),
            "y_iterate_cv": iterate_cv,
            "runtime": time.perf_counter() - t_start,
        }
        return DRRPRun(
            weights=final.weights,
            proxy=final.proxy,
            p=p_k,
            sigma=sigma_df,
            sigma_nominal=sig_nom_df,
            weights_nominal=nominal.weights,
            iterations=k,
            converged=converged,
            history=pd.DataFrame(rows),
            info=info,
        )

    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        result = self.run(problem.returns)
        info = {
            "status": "optimal" if result.converged else "max_iter",
            "iterations": result.iterations,
            "converged": result.converged,
            **result.info,
            "erc_cv_worst_case": risk_contribution_cv(result.weights, result.sigma),
            "p": result.p,
            "history": result.history,
        }
        if self.compute_gap:
            gap = saddle_point_gap(
                problem.returns, self.ambiguity_set(problem.n_scenarios), result.p, self.kappa
            )
            info.update(saddle_gap=gap["gap"], saddle_gap_rel=gap["relative_gap"])
        return result.weights, info
