"""High-level loaders that return analysis-ready return panels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from drrp.data.cache import DataCache
from drrp.data.french import parse_french_csv, read_zip_text, select_block
from drrp.data.transforms import compound_returns, excess_returns
from drrp.utils.validation import check_datetime_index, check_finite

Frequency = Literal["weekly", "daily"]
Weighting = Literal["value", "equal"]

_BLOCK_PREFIX = {
    "value": "Average Value Weighted Returns",
    "equal": "Average Equal Weighted Returns",
}
_PERIODS_PER_YEAR = {"weekly": 52, "daily": 252}
_RF_COLUMN = "RF"


@dataclass(frozen=True)
class MarketData:
    """A panel of asset returns with the matching risk-free rate.

    Args:
        returns: Total simple returns (DatetimeIndex x assets), in decimals.
        risk_free: Risk-free simple return per period, indexed like returns.
        frequency: "weekly" or "daily".
        metadata: Provenance (source files, checksums, CRSP vintage, weighting).
    """

    returns: pd.DataFrame
    risk_free: pd.Series
    frequency: Frequency
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_datetime_index("returns", self.returns.index)
        check_finite("returns", self.returns)
        check_finite("risk_free", self.risk_free)
        if not self.returns.index.equals(self.risk_free.index):
            raise ValueError("returns and risk_free must share an identical index.")
        if self.frequency not in _PERIODS_PER_YEAR:
            raise ValueError(f"Unknown frequency {self.frequency!r}.")

    @property
    def excess_returns(self) -> pd.DataFrame:
        """Asset returns in excess of the risk-free rate."""
        return excess_returns(self.returns, self.risk_free)

    @property
    def periods_per_year(self) -> int:
        """Annualization factor (52 for weekly, 252 for daily)."""
        return _PERIODS_PER_YEAR[self.frequency]

    @property
    def assets(self) -> pd.Index:
        """Asset labels."""
        return self.returns.columns


def load_industry_returns(
    n_industries: Literal[30, 49] = 30,
    frequency: Frequency = "weekly",
    weighting: Weighting = "value",
    cache: DataCache | None = None,
    refresh: bool = False,
) -> MarketData:
    """Load French industry portfolio returns and the matching risk-free rate.

    Weekly returns compound daily industry returns onto the week-end dates of French's
    weekly factor file and use its weekly RF, as in the original implementation.
    Results are cached locally; repeated calls do not hit the network.

    Args:
        n_industries: 30 or 49 industry portfolios.
        frequency: "weekly" (compounded from daily) or "daily".
        weighting: "value" or "equal" weighted portfolios.
        cache: DataCache to use; defaults to DataCache().
        refresh: If True, re-download raw files (old versions are archived).

    Returns:
        MarketData with total returns, risk-free rate and provenance metadata.

    Raises:
        ValueError: On invalid arguments or inconsistent source data.
    """
    if n_industries not in (30, 49):
        raise ValueError(f"n_industries must be 30 or 49, got {n_industries}.")
    if frequency not in _PERIODS_PER_YEAR:
        raise ValueError(f"frequency must be 'weekly' or 'daily', got {frequency!r}.")
    if weighting not in _BLOCK_PREFIX:
        raise ValueError(f"weighting must be 'value' or 'equal', got {weighting!r}.")

    cache = cache if cache is not None else DataCache()
    industry_key = f"industry{n_industries}_daily"
    factor_key = "ff3_weekly" if frequency == "weekly" else "ff3_daily"

    industry_zip = cache.get_raw(industry_key, refresh=refresh)
    factor_zip = cache.get_raw(factor_key, refresh=refresh)
    industry_meta = cache.raw_metadata(industry_key) or {}
    factor_meta = cache.raw_metadata(factor_key) or {}
    sources = {industry_key: industry_meta.get("sha256"), factor_key: factor_meta.get("sha256")}

    name = f"industry{n_industries}_{weighting}_{frequency}"
    frame = cache.load_frame(name, sources)
    if frame is None:
        daily = select_block(
            parse_french_csv(read_zip_text(industry_zip)), _BLOCK_PREFIX[weighting]
        )
        factors = parse_french_csv(read_zip_text(factor_zip))["main"]
        if _RF_COLUMN in daily.columns:
            raise ValueError(f"Asset column name collides with {_RF_COLUMN!r}.")
        if daily.isna().any().any():
            raise ValueError("Industry returns contain missing values (-99.99/-999).")
        if frequency == "weekly":
            returns = compound_returns(daily, factors.index)
        else:
            returns = daily.loc[daily.index <= factors.index[-1]]
        missing_rf = returns.index.difference(factors.index)
        if len(missing_rf) > 0:
            raise ValueError(f"{len(missing_rf)} return dates have no RF observation.")
        frame = returns.assign(**{_RF_COLUMN: factors[_RF_COLUMN].reindex(returns.index)})
        cache.save_frame(name, frame, sources)

    returns = frame.drop(columns=_RF_COLUMN)
    risk_free = frame[_RF_COLUMN].rename("RF")
    metadata = {
        "name": name,
        "n_industries": n_industries,
        "weighting": weighting,
        "frequency": frequency,
        "sources": sources,
        "crsp_vintage": industry_meta.get("crsp_vintage"),
        "downloaded_at_utc": industry_meta.get("downloaded_at_utc"),
        "cache_root": str(cache.root),
    }
    return MarketData(returns=returns, risk_free=risk_free, frequency=frequency, metadata=metadata)
