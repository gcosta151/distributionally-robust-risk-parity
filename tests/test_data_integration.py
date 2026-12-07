"""Integration checks against the local Ken French data cache (skipped if absent)."""

from __future__ import annotations

import pandas as pd
import pytest

from drrp.data.cache import DataCache
from drrp.data.french import get_dataset, parse_french_csv, read_zip_text
from drrp.data.loader import load_industry_returns
from drrp.data.transforms import compound_returns

pytestmark = pytest.mark.data


def _cache_or_skip(*keys: str) -> DataCache:
    cache = DataCache()
    missing = [k for k in keys if not cache.raw_path(get_dataset(k)).is_file()]
    if missing:
        pytest.skip(f"Local data cache missing {missing}; run the e0 experiment first.")
    return cache


def test_weekly_industry_panel_is_clean() -> None:
    cache = _cache_or_skip("industry30_daily", "ff3_weekly")
    data = load_industry_returns(cache=cache)
    assert data.returns.shape[1] == 30
    assert data.returns.loc["1998":].notna().all().all()
    assert data.metadata["crsp_vintage"] is not None
    assert (data.returns.abs() < 1.0).all().all()


def test_weekly_compounding_matches_french_weekly_market() -> None:
    """Compounded daily market returns match French's weekly file to a few bp.

    A one-day misalignment would produce errors of the order of daily market moves
    (~1%); residual differences come from rounding of the daily RF rate.
    """
    cache = _cache_or_skip("ff3_daily", "ff3_weekly")
    daily = parse_french_csv(read_zip_text(cache.get_raw("ff3_daily")))["main"]
    weekly = parse_french_csv(read_zip_text(cache.get_raw("ff3_weekly")))["main"]
    market = compound_returns((daily["Mkt-RF"] + daily["RF"]).to_frame("m"), weekly.index)["m"]
    reference = (weekly["Mkt-RF"] + weekly["RF"]).reindex(market.index)
    error = (market - reference).abs().loc["1998":]
    assert error.max() < 1e-3
    assert error.mean() < 2e-4


def test_cached_frame_is_reused() -> None:
    cache = _cache_or_skip("industry30_daily", "ff3_weekly")
    first = load_industry_returns(cache=cache)
    second = load_industry_returns(cache=cache)
    pd.testing.assert_frame_equal(first.returns, second.returns)
