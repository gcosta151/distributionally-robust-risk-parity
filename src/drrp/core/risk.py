"""Portfolio risk measures and risk decompositions.

The variance-based risk contribution of asset i is R_i = x_i [Sigma x]_i (Eq. 10),
with sum_i R_i = x' Sigma x. Risk concentration is summarised by the coefficient of
variation of the risk contributions (Eq. 38); a perfect risk parity portfolio has CV = 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from drrp.utils.validation import check_finite, check_index


def _aligned_arrays(weights: pd.Series, cov: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Validate labels and return (w, Sigma) as arrays ordered like weights.index."""
    check_index("covariance rows", weights.index, cov.index)
    check_index("covariance columns", weights.index, cov.columns)
    w = weights.to_numpy(dtype=float)
    sigma = cov.reindex(index=weights.index, columns=weights.index).to_numpy(dtype=float)
    check_finite("weights", w)
    check_finite("covariance", sigma)
    return w, sigma


def portfolio_variance(weights: pd.Series, cov: pd.DataFrame) -> float:
    """Return the portfolio variance x' Sigma x.

    Args:
        weights: Portfolio weights indexed by asset.
        cov: Covariance matrix indexed by asset on both axes.

    Returns:
        Portfolio variance as a float.
    """
    w, sigma = _aligned_arrays(weights, cov)
    return float(w @ sigma @ w)


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Return the variance risk contributions R_i = x_i [Sigma x]_i (Eq. 10).

    Args:
        weights: Portfolio weights indexed by asset.
        cov: Covariance matrix indexed by asset on both axes.

    Returns:
        Series of risk contributions (sums to the portfolio variance).
    """
    w, sigma = _aligned_arrays(weights, cov)
    return pd.Series(w * (sigma @ w), index=weights.index)


def risk_contribution_cv(weights: pd.Series, cov: pd.DataFrame, ddof: int = 1) -> float:
    """Coefficient of variation of the risk contributions (Eq. 38).

    CV = SD(x o Sigma x) / ((1/n) x' Sigma x). The default ddof=1 matches the
    original Julia implementation (`std` with Bessel's correction).

    Args:
        weights: Portfolio weights indexed by asset.
        cov: Covariance matrix indexed by asset on both axes.
        ddof: Delta degrees of freedom for the standard deviation.

    Returns:
        Coefficient of variation (0 for perfect risk parity).

    Raises:
        ValueError: If the portfolio variance is not strictly positive.
    """
    contributions = risk_contributions(weights, cov).to_numpy()
    mean = float(contributions.mean())
    if mean <= 0.0:
        raise ValueError(f"Portfolio variance must be positive to compute CV (got {mean:.3e}).")
    return float(np.std(contributions, ddof=ddof) / mean)
