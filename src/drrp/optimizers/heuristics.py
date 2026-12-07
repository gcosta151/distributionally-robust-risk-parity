"""Simple allocation heuristics used as reference strategies."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from drrp.optimizers.base import AllocationProblem, OptimizationError, Optimizer


class EqualWeight(Optimizer):
    """Equal-weight (1/n) portfolio.

    Args:
        name: Display name.
    """

    def __init__(self, name: str = "EqualWeight") -> None:
        super().__init__(name)

    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        n = problem.n_assets
        return pd.Series(1.0 / n, index=problem.assets), {}


class InverseVolatility(Optimizer):
    """Inverse-volatility portfolio, w_i proportional to 1 / sigma_i.

    This is the risk parity portfolio when correlations are ignored.

    Args:
        name: Display name.
    """

    def __init__(self, name: str = "InverseVol") -> None:
        super().__init__(name)

    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        vols = problem.returns.std(ddof=0)
        if (vols <= 0).any() or not np.isfinite(vols).all():
            bad = list(vols.index[(vols <= 0) | ~np.isfinite(vols)])
            raise OptimizationError(f"Non-positive volatility for assets {bad}.")
        inv = 1.0 / vols
        return inv / inv.sum(), {}
