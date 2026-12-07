"""Synthetic return generators for algorithm tests and computational benchmarks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def paper_factor_returns(
    n_assets: int,
    n_scenarios: int,
    n_factors: int = 4,
    seed: int | None = None,
) -> pd.DataFrame:
    """Factor-structured returns as generated in the original DRO_RP_Performance.jl.

    Julia: F = randn(T, k) / 50; R = (rand(k, n)' * F' + randn(n, T) / 40 .+ 0.025)'.
    (Same distribution; numpy's RNG produces different draws than Julia's.)

    Args:
        n_assets: Number of assets n.
        n_scenarios: Number of scenarios T.
        n_factors: Number of factors k (4 in the paper).
        seed: Seed for numpy's default_rng.

    Returns:
        DataFrame (T x n) with columns "Asset0", ..., indexed by scenario number.
    """
    rng = np.random.default_rng(seed)
    factors = rng.standard_normal((n_scenarios, n_factors)) / 50.0
    loadings = rng.random((n_factors, n_assets))
    noise = rng.standard_normal((n_scenarios, n_assets)) / 40.0
    data = factors @ loadings + noise + 0.025
    columns = [f"Asset{i}" for i in range(n_assets)]
    return pd.DataFrame(data, columns=columns, index=pd.RangeIndex(n_scenarios, name="scenario"))
