"""Nominal risk parity via the convex log-barrier formulation.

Following Bai, Scheinberg & Tutuncu (2016) and Eq. (11) of Costa & Kwon (2022), the
equal-risk-contribution (ERC) portfolio is recovered from

    y* = argmin_{y > 0}  0.5 y' Sigma y - kappa * sum_i ln(y_i),     x* = y* / 1'y*.

The first-order conditions give y_i [Sigma y]_i = kappa for all i, i.e. equal risk
contributions, and the normalized solution is independent of kappa > 0 (Theorem 2.3).
Numerical details:
    * The quadratic term is modelled as sum_squares(F y) with F'F = Sigma, which is
      exact and avoids CVXPY's numerical PSD check on quad_form.
    * Sigma is rescaled by its mean variance before solving. Risk parity weights are
      invariant to positive scaling of Sigma (Corollary 2.4), and O(1) data improves
      solver accuracy.
    * Conic solvers handle ln(y) through exponential cones, which typically yields ERC
      residuals (CV) around 1e-5. By default the conic solution is refined by a few
      damped Newton steps on the same strictly convex objective (gradient
      Sigma y - kappa / y = 0), which reaches machine-precision ERC. This is a
      refinement of the same convex program, not a different model; set polish=False
      to use the raw conic solution.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd

from drrp.core.estimation import weighted_covariance
from drrp.core.risk import risk_contribution_cv
from drrp.core.variables import IndexedVariable
from drrp.optimizers.base import AllocationProblem, OptimizationError, Optimizer
from drrp.utils.validation import check_finite, is_psd, is_symmetric

_ACCEPTED_STATUSES = (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)


def psd_factor(cov: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Return F (k x n) with F'F = cov, from the eigendecomposition of a PSD matrix.

    Eigenvalues within -tol * lambda_max of zero are clipped to zero and their rows
    dropped.

    Args:
        cov: Symmetric PSD matrix (n x n).
        tol: Relative tolerance for treating eigenvalues as zero.

    Returns:
        Factor matrix F with F'F = cov (up to clipping of tiny eigenvalues).
    """
    eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
    keep = eigvals > tol * max(1.0, float(np.max(np.abs(eigvals))))
    return np.sqrt(eigvals[keep])[:, None] * eigvecs[:, keep].T


def _newton_polish(
    sigma: np.ndarray,
    y0: np.ndarray,
    kappa: float,
    max_iter: int = 20,
    grad_tol: float = 1e-12,
) -> tuple[np.ndarray, int]:
    """Refine a solution of min 0.5 y'Sigma y - kappa sum ln y with damped Newton steps.

    The objective is strictly convex on y > 0 with Hessian Sigma + kappa diag(1/y^2),
    so Newton's method from a near-optimal start converges quadratically. A
    backtracking line search keeps y > 0 and enforces monotone decrease of the
    objective. Near the optimum the predicted decrease falls below the floating-point
    resolution of the objective, so the Armijo test becomes unreliable; there the step
    is instead accepted if it reduces the scaled optimality residual max_i |y_i g_i|.

    Args:
        sigma: Covariance matrix (n x n), already scaled.
        y0: Strictly positive starting point (e.g. the conic solution).
        kappa: Log-barrier weight.
        max_iter: Maximum Newton iterations.
        grad_tol: Stop when the scaled residual max_i |y_i [Sigma y]_i - kappa| / kappa
            (equal to max_i |y_i g_i| / kappa) is below this.

    Returns:
        Tuple (refined y, number of Newton iterations taken).
    """

    def objective(y: np.ndarray) -> float:
        return 0.5 * float(y @ sigma @ y) - kappa * float(np.sum(np.log(y)))

    def residual(y: np.ndarray) -> float:
        return float(np.max(np.abs(y * (sigma @ y) - kappa))) / kappa

    y = np.asarray(y0, dtype=float).copy()
    f = objective(y)
    for k in range(max_iter):
        res = residual(y)
        if res < grad_tol:
            return y, k
        grad = sigma @ y - kappa / y
        hess = sigma + np.diag(kappa / y**2)
        step = np.linalg.solve(hess, -grad)
        decrement = -float(grad @ step)
        t = 1.0
        while np.any(y + t * step <= 0) and t > 1e-12:
            t *= 0.5
        if decrement > 1e-10 * max(1.0, abs(f)):
            while objective(y + t * step) > f - 1e-4 * t * decrement and t > 1e-12:
                t *= 0.5
        else:
            while residual(y + t * step) >= res and t > 1e-12:
                t *= 0.5
        if t <= 1e-12:
            return y, k
        y = y + t * step
        f = objective(y)
    return y, max_iter


@dataclass(frozen=True)
class RiskParityResult:
    """Result of a single log-barrier risk parity solve.

    Args:
        proxy: Unnormalized solution y* (positive) of the problem with the original
            (unscaled) Sigma, so that y_i [Sigma y]_i = kappa.
        weights: Normalized ERC portfolio x* = y* / 1'y*.
        objective: Objective 0.5 y'Sigma y - kappa sum ln y at y* (original scale).
        status: CVXPY status string.
        erc_cv: Coefficient of variation of risk contributions of x* under Sigma.
        solver_stats: Solver diagnostics (iterations, solve time, polish details).
    """

    proxy: pd.Series
    weights: pd.Series
    objective: float
    status: str
    erc_cv: float
    solver_stats: dict[str, Any] = field(default_factory=dict)


class NominalRiskParity(Optimizer):
    """Equal-risk-contribution portfolio from the log-barrier convex program.

    The covariance is the sample (uniform-probability) covariance of the estimation
    window, Eq. (6) with p = q.

    Args:
        kappa: Log-barrier weight kappa > 0 (does not affect normalized weights).
        solver: CVXPY solver name.
        solver_options: Extra keyword arguments passed to cvxpy.Problem.solve.
        polish: If True, refine the conic solution with damped Newton steps on the same
            objective (see module docstring).
        erc_tol: Maximum accepted coefficient of variation of risk contributions; the
            solve fails loudly if the ERC condition is not met. Defaults to 1e-8 with
            polishing and 1e-4 without.
        name: Display name.
    """

    def __init__(
        self,
        kappa: float = 1.0,
        solver: str = cp.CLARABEL,
        solver_options: dict[str, Any] | None = None,
        polish: bool = True,
        erc_tol: float | None = None,
        name: str = "NominalRP",
    ) -> None:
        super().__init__(name)
        if not kappa > 0:
            raise ValueError(f"kappa must be positive, got {kappa}.")
        if erc_tol is None:
            erc_tol = 1e-8 if polish else 1e-4
        if not erc_tol > 0:
            raise ValueError(f"erc_tol must be positive, got {erc_tol}.")
        self.kappa = float(kappa)
        self.solver = solver
        self.solver_options = dict(solver_options or {})
        self.polish = bool(polish)
        self.erc_tol = float(erc_tol)
        self.params = {
            "kappa": self.kappa,
            "solver": self.solver,
            "polish": self.polish,
            "erc_tol": self.erc_tol,
        }

    def solve_covariance(self, cov: pd.DataFrame) -> RiskParityResult:
        """Solve the log-barrier risk parity problem for a given covariance matrix.

        Args:
            cov: Symmetric PSD covariance matrix indexed by asset on both axes.

        Returns:
            RiskParityResult with the proxy y*, normalized weights and diagnostics.

        Raises:
            ValueError: If cov is not square, labelled consistently, symmetric and PSD.
            OptimizationError: If the solver fails or the ERC check is not met.
        """
        if not isinstance(cov, pd.DataFrame) or cov.shape[0] != cov.shape[1]:
            raise ValueError("cov must be a square DataFrame.")
        if not cov.index.equals(cov.columns):
            raise ValueError("cov index and columns must be identical and in the same order.")
        sigma = cov.to_numpy(dtype=float)
        check_finite("cov", sigma)
        if not is_symmetric(sigma):
            raise ValueError("cov is not symmetric.")
        if not is_psd(sigma):
            raise ValueError("cov is not positive semi-definite.")

        cov_scale = float(np.mean(np.diag(sigma)))
        if not cov_scale > 0:
            raise ValueError("cov has a non-positive mean variance.")
        sigma_scaled = sigma / cov_scale
        factor = psd_factor(sigma_scaled)
        y = IndexedVariable(cov.index, name="y")
        objective = cp.Minimize(
            0.5 * cp.sum_squares(factor @ y.variable) - self.kappa * cp.sum(cp.log(y.variable))
        )
        problem = cp.Problem(objective)
        try:
            with warnings.catch_warnings():
                # "optimal_inaccurate" is accepted only if the polished solution passes the
                # ERC check below; the status is reported in the result instead.
                warnings.filterwarnings("ignore", message="Solution may be inaccurate")
                problem.solve(solver=self.solver, **self.solver_options)
        except cp.error.SolverError as exc:
            raise OptimizationError(f"{self.name}: solver {self.solver} failed: {exc}") from exc

        if problem.status not in _ACCEPTED_STATUSES:
            raise OptimizationError(f"{self.name}: solver returned status {problem.status!r}.")
        proxy = y.series
        if not np.isfinite(proxy).all() or (proxy <= 0).any():
            raise OptimizationError(f"{self.name}: solver returned a non-positive proxy y.")

        conic_cv = risk_contribution_cv(proxy / proxy.sum(), cov)
        polish_iters = 0
        if self.polish:
            refined, polish_iters = _newton_polish(sigma_scaled, proxy.to_numpy(), self.kappa)
            proxy = pd.Series(refined, index=cov.index)

        # Undo the scaling: if y_s solves the problem with Sigma / s, then y = y_s / sqrt(s)
        # solves it with Sigma (y_i [Sigma y]_i = kappa), so the proxy is in original units.
        proxy = proxy / np.sqrt(cov_scale)
        weights = proxy / proxy.sum()
        erc_cv = risk_contribution_cv(weights, cov)
        if erc_cv > self.erc_tol:
            raise OptimizationError(
                f"{self.name}: ERC residual CV = {erc_cv:.2e} exceeds tolerance {self.erc_tol:.0e} "
                f"(status {problem.status!r})."
            )
        stats = problem.solver_stats
        return RiskParityResult(
            proxy=proxy,
            weights=weights,
            objective=0.5 * float(proxy @ sigma @ proxy)
            - self.kappa * float(np.sum(np.log(proxy))),
            status=str(problem.status),
            erc_cv=erc_cv,
            solver_stats={
                "solver": stats.solver_name,
                "iterations": stats.num_iters,
                "solver_time": stats.solve_time,
                "cov_scale": cov_scale,
                "conic_erc_cv": conic_cv,
                "polish_iterations": polish_iters,
            },
        )

    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        cov = weighted_covariance(problem.returns)
        result = self.solve_covariance(cov)
        info = {
            "status": result.status,
            "erc_cv": result.erc_cv,
            "polish": self.polish,
            "objective": result.objective,
            "kappa": self.kappa,
            **result.solver_stats,
        }
        return result.weights, info


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    assets = [f"Asset{i}" for i in range(10)]
    scenarios = pd.DataFrame(rng.standard_normal((104, 10)) * 0.02, columns=assets)
    solution = NominalRiskParity().solve(AllocationProblem(returns=scenarios))
    print(solution.weights.round(4))
    print({k: solution.info[k] for k in ("erc_cv", "conic_erc_cv", "iterations")}, solution.status)
