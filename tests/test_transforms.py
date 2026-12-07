"""Tests for return compounding and excess returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drrp.data.transforms import compound_returns, excess_returns


def test_compounding_matches_product_and_drops_partial_period() -> None:
    days = pd.DatetimeIndex(
        ["2000-01-03", "2000-01-04", "2000-01-07", "2000-01-10", "2000-01-14", "2000-01-17"]
    )
    daily = pd.DataFrame({"A": [0.01, -0.02, 0.03, 0.00, 0.01, 0.05]}, index=days)
    ends = pd.DatetimeIndex(["2000-01-07", "2000-01-14"])
    weekly = compound_returns(daily, ends)
    assert list(weekly.index) == list(ends)
    assert weekly.loc["2000-01-07", "A"] == pytest.approx(1.01 * 0.98 * 1.03 - 1)
    assert weekly.loc["2000-01-14", "A"] == pytest.approx(1.00 * 1.01 - 1)


def test_compounding_detects_gaps() -> None:
    days = pd.DatetimeIndex(["2000-01-03", "2000-01-14", "2000-01-21"])
    daily = pd.DataFrame({"A": [0.01, 0.01, 0.01]}, index=days)
    ends = pd.DatetimeIndex(["2000-01-07", "2000-01-10", "2000-01-14", "2000-01-21"])
    with pytest.raises(ValueError, match="no observations"):
        compound_returns(daily, ends)


def test_compounding_rejects_nan() -> None:
    days = pd.DatetimeIndex(["2000-01-03", "2000-01-07"])
    daily = pd.DataFrame({"A": [0.01, np.nan]}, index=days)
    with pytest.raises(ValueError):
        compound_returns(daily, pd.DatetimeIndex(["2000-01-07"]))


def test_excess_returns_requires_identical_index() -> None:
    idx = pd.date_range("2000-01-07", periods=3, freq="W-FRI")
    returns = pd.DataFrame({"A": [0.01, 0.02, 0.03]}, index=idx)
    rf = pd.Series([0.001] * 3, index=idx)
    assert excess_returns(returns, rf)["A"].tolist() == pytest.approx([0.009, 0.019, 0.029])
    with pytest.raises(ValueError):
        excess_returns(returns, rf.iloc[:2])
