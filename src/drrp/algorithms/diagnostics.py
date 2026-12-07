"""Optimality diagnostics for the DRRP minimax problem.

For a candidate adversarial distribution p, let y(p) = argmin_y f(y, p) (the risk
parity proxy for Sigma(p)) and phi(p) = f(y(p), p). The saddle-point gap

    gap(p) = max_{p' in U} f(y(p), p') - phi(p) >= 0

is zero exactly at the saddle point (Lemma 3.2). The inner maximization is a concave
quadratic program over the ambiguity set and is solved here with CVXPY, which gives an
algorithm-independent certificate for comparing methods.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from drrp.algorithms.common import objective_p_form, scenario_moments
from drrp.ambiguity.sets import AmbiguitySet
from drrp.optimizers.base import OptimizationError
from drrp.optimizers.risk_parity import NominalRiskParity


def worst_case_distribution(pi: np.ndarray, ambiguity: AmbiguitySet) -> tuple[np.ndarray, float]:
    """Maximize the scenario variance of pi over the ambiguity set.

    Solves max_{p in U} p' pi^2 - (p' pi)^2 (Eq. 8b).

    Args:
        pi: Portfolio return scenarios (length T).
        ambiguity: Ambiguity set.

    Returns:
        Tuple (maximizing p, maximal variance).

    Raises:
        OptimizationError: If the solve fails.
    """
    p = cp.Variable(ambiguity.n_scenarios, nonneg=True)
    constraints = [cp.sum(p) == 1.0]
    if ambiguity.radius > 0:
        constraints.append(
            ambiguity.divergence.cvxpy_expr(p, ambiguity.nominal) <= ambiguity.radius
        )
    else:
        constraints = [p == ambiguity.nominal]
    problem = cp.Problem(cp.Maximize(pi**2 @ p - cp.square(pi @ p)), constraints)
    problem.solve(solver=cp.CLARABEL)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise OptimizationError(f"Worst-case distribution solve returned {problem.status!r}.")
    p_star = np.clip(np.asarray(p.value, dtype=float), 0.0, None)
    p_star /= p_star.sum()
    return p_star, float(problem.value)


def saddle_point_gap(
    returns: pd.DataFrame,
    ambiguity: AmbiguitySet,
    p: np.ndarray,
    kappa: float = 1.0,
) -> dict[str, float]:
    """Saddle-point gap of a candidate adversarial distribution p.

    Args:
        returns: Scenario matrix (T x n).
        ambiguity: Ambiguity set used by the algorithm.
        p: Candidate distribution.
        kappa: Log-barrier weight.

    Returns:
        Dict with "phi" (min over y at p), "upper" (max over p' at y(p)), "gap" and
        "relative_gap" (gap / max(1, |phi|)).
    """
    R = returns.to_numpy(dtype=float)
    _, sigma = scenario_moments(R, p)
    assets = returns.columns
    rp = NominalRiskParity(kappa=kappa).solve_covariance(
        pd.DataFrame(sigma, index=assets, columns=assets)
    )
    y = rp.proxy.to_numpy()
    pi = R @ y
    phi = objective_p_form(p, y, pi, kappa)
    _, max_var = worst_case_distribution(pi, ambiguity)
    upper = 0.5 * max_var - kappa * float(np.sum(np.log(y)))
    gap = max(upper - phi, 0.0)
    return {"phi": phi, "upper": upper, "gap": gap, "relative_gap": gap / max(1.0, abs(phi))}
