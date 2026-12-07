"""Return transformations: period compounding and excess returns."""

from __future__ import annotations

import numpy as np
import pandas as pd

from drrp.utils.validation import check_datetime_index, check_finite


def compound_returns(returns: pd.DataFrame, period_ends: pd.DatetimeIndex) -> pd.DataFrame:
    """Compound high-frequency simple returns into periods ending at period_ends.

    The return for period k is prod_{d in (end_{k-1}, end_k]} (1 + r_d) - 1. This
    mirrors the original implementation, which compounded daily industry returns onto
    the dates of French's weekly factor file. Observations after the last period end
    are dropped (incomplete period).

    Args:
        returns: High-frequency simple returns (DatetimeIndex, sorted, no NaN).
        period_ends: Sorted, unique period-end dates.

    Returns:
        DataFrame indexed by the period ends that contain at least one observation.

    Raises:
        ValueError: If inputs are unsorted, contain NaN, or a period end inside the
            data range receives no observations (a gap in the data).
    """
    check_datetime_index("returns", returns.index)
    check_datetime_index("period_ends", period_ends)
    check_finite("returns", returns)

    in_range = returns.index <= period_ends[-1]
    data = returns.loc[in_range]
    positions = period_ends.searchsorted(data.index, side="left")
    labels = period_ends[positions]
    growth = np.log1p(data.to_numpy(dtype=float))
    summed = pd.DataFrame(growth, index=labels, columns=data.columns).groupby(level=0).sum()
    compounded = np.expm1(summed)
    compounded.index = pd.DatetimeIndex(compounded.index, name=returns.index.name)

    expected = period_ends[(period_ends >= data.index[0]) & (period_ends <= data.index[-1])]
    missing = expected.difference(compounded.index)
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} period end(s) received no observations, e.g. {list(missing[:3])}."
        )
    return compounded


def excess_returns(returns: pd.DataFrame, risk_free: pd.Series) -> pd.DataFrame:
    """Subtract the risk-free rate from each asset's return.

    Args:
        returns: Asset simple returns.
        risk_free: Risk-free simple return per period, indexed exactly like returns.

    Returns:
        Excess returns with the same shape as returns.

    Raises:
        ValueError: If the indices are not identical.
    """
    if not returns.index.equals(risk_free.index):
        raise ValueError("returns and risk_free must share an identical index.")
    return returns.sub(risk_free, axis=0)
