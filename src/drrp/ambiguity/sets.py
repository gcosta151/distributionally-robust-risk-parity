"""Ambiguity sets U(q, d) = {p in simplex : D(p, q) <= d} and their projections."""

from __future__ import annotations

import warnings
from typing import Any

import cvxpy as cp
import numpy as np

from drrp.ambiguity.divergences import Divergence, DivergenceType, get_divergence
from drrp.optimizers.base import OptimizationError

_ACCEPTED = (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)


class AmbiguitySet:
    """Divergence ball around the uniform nominal distribution (Eq. 13).

    The radius is d = omega**power * B(T) (Eqs. 19-21), with B(T) the practical upper
    bound of the divergence for T scenarios (Eq. 18), exactly as in the original
    `distLim` function.

    Args:
        divergence: A DivergenceType, its string value ("KL", "SKL", "JS", "H", "TV") or a
            Divergence instance.
        omega: Degree of robustness in [0, 1].
        n_scenarios: Number of scenarios T >= 2.
        solver: CVXPY solver for the projection problem.
        solver_options: Extra keyword arguments for cvxpy.Problem.solve.
    """

    def __init__(
        self,
        divergence: DivergenceType | str | Divergence,
        omega: float,
        n_scenarios: int,
        solver: str = cp.CLARABEL,
        solver_options: dict[str, Any] | None = None,
    ) -> None:
        if not 0.0 <= omega <= 1.0:
            raise ValueError(f"omega must lie in [0, 1], got {omega}.")
        if n_scenarios < 2:
            raise ValueError(f"n_scenarios must be >= 2, got {n_scenarios}.")
        self.divergence = get_divergence(divergence)
        self.omega = float(omega)
        self.n_scenarios = int(n_scenarios)
        self.nominal = np.full(n_scenarios, 1.0 / n_scenarios)
        self.upper_bound = self.divergence.upper_bound(n_scenarios)
        self.radius = self.omega**self.divergence.radius_power * self.upper_bound
        self.solver = solver
        self.solver_options = dict(solver_options or {})
        self._problem: cp.Problem | None = None
        self._u: cp.Parameter | None = None
        self._p: cp.Variable | None = None
        self._inv_scale: cp.Parameter | None = None
        self.fallback_count = 0

    def __repr__(self) -> str:
        return (
            f"AmbiguitySet({self.divergence.key}, omega={self.omega}, T={self.n_scenarios}, "
            f"radius={self.radius:.6g})"
        )

    def __getstate__(self) -> dict:
        # Compiled CVXPY problems are rebuilt lazily; keep the object picklable.
        state = self.__dict__.copy()
        state.update(_problem=None, _u=None, _p=None, _inv_scale=None)
        return state

    def distance(self, p: np.ndarray) -> float:
        """Divergence D(p, q) from the nominal distribution."""
        return self.divergence.value(np.asarray(p, dtype=float), self.nominal)

    def contains(self, p: np.ndarray, tol: float = 1e-7) -> bool:
        """Return True if p lies in the ambiguity set within tolerance."""
        p = np.asarray(p, dtype=float)
        return bool(
            p.shape == (self.n_scenarios,)
            and np.all(p >= -tol)
            and abs(p.sum() - 1.0) <= tol
            and self.distance(np.clip(p, 0.0, None)) <= self.radius + tol
        )

    def _build(self) -> None:
        # Numerically robust form of min ||p - u||^2 with the same minimizer:
        #   * scaled variables z = T p (entries of order one instead of 1/T);
        #   * with a = T u, ||z - a||^2 = ||z||^2 - 2 a'z + const, divided by
        #     s = max(1, ||a||_inf): minimize (1/s) ||z||^2 - 2 (a/s)'z.
        # Far-away points (large gradient steps) then keep all coefficients O(1).
        T = self.n_scenarios
        z = cp.Variable(T, nonneg=True, name="z")
        inv_scale = cp.Parameter(nonneg=True, name="inv_scale")
        direction = cp.Parameter(T, name="direction")
        constraints = [
            cp.sum(z) == T,
            self.divergence.cvxpy_expr(z / T, self.nominal) <= self.radius,
        ]
        objective = cp.Minimize(inv_scale * cp.sum_squares(z) - 2 * (direction @ z))
        self._problem = cp.Problem(objective, constraints)
        self._u, self._inv_scale, self._p = direction, inv_scale, z

    def _solve_projection(self, solver: str, options: dict[str, Any]) -> np.ndarray | None:
        """Solve the cached projection problem; return z or None on failure.

        An "optimal_inaccurate" status is accepted only if the solution is feasible for
        the ambiguity set within 1e-7 (after clipping and renormalization).
        """
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Solution may be inaccurate")
                self._problem.solve(solver=solver, **options)
        except cp.error.SolverError:
            return None
        if self._problem.status not in _ACCEPTED or self._p.value is None:
            return None
        z = np.asarray(self._p.value, dtype=float)
        if self._problem.status == cp.OPTIMAL_INACCURATE:
            p = np.clip(z, 0.0, None)
            if not self.contains(p / p.sum(), tol=1e-7):
                return None
        return z

    def project(self, u: np.ndarray) -> np.ndarray:
        """Euclidean projection onto the ambiguity set (Eq. 29).

        Solves min ||p - u||^2 s.t. 1'p = 1, p >= 0, D(p, q) <= d, in a rescaled
        form with the same minimizer (see _build). The compiled CVXPY problem is cached and
        re-solved with a new parameter value, which gives the same solution as
        rebuilding it (as the original code did) at lower cost. If the primary solver
        fails, the projection is retried with SCS at high accuracy and the fallback is
        counted in `fallback_count`. Tiny negative entries from solver tolerance are
        clipped and the result is renormalized to the simplex.

        Args:
            u: Point to project (length T).

        Returns:
            Projected probability vector.

        Raises:
            OptimizationError: If the projection solve fails.
        """
        u = np.asarray(u, dtype=float)
        if u.shape != (self.n_scenarios,) or not np.all(np.isfinite(u)):
            raise OptimizationError(
                f"Projection input must be a finite vector of length {self.n_scenarios}."
            )
        if self.radius == 0.0:
            return self.nominal.copy()
        if self._problem is None:
            self._build()
        a = self.n_scenarios * u
        scale = max(1.0, float(np.max(np.abs(a))))
        self._u.value = a / scale
        self._inv_scale.value = 1.0 / scale
        z = self._solve_projection(self.solver, self.solver_options)
        if z is None:
            z = self._solve_projection(cp.SCS, {"eps": 1e-9, "max_iters": 200_000})
            if z is None:
                raise OptimizationError(
                    f"Projection onto {self!r} failed with {self.solver} and the SCS fallback."
                )
            self.fallback_count += 1
        p = np.clip(z, 0.0, None)
        return p / p.sum()
