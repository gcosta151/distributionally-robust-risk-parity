"""Uniform per-model portfolio analytics: computed from a backtest, saved and reloaded.

Every model (heuristic, convex model or iterative algorithm) produces the same set of
outputs, matching the analytics reported in Costa & Kwon (2022), Sec. 4:

    summary          annualized excess return (arithmetic and geometric), volatility,
                     Sharpe ratio, CAGR, max drawdown, final wealth, average turnover,
                     average ex-post CV (Table 5), average ex-ante CV, run statistics
    timeseries       per period: total return, risk-free, excess return, wealth,
                     drawdown (Fig. 2 wealth evolution)
    rebalances       per rebalance: turnover, ex-ante volatility and CV under the
                     nominal estimation-window covariance, ex-post CV under the next-year
                     covariance (note 12), solver diagnostics
    weights          target weights per rebalance (Fig. 1); drifted pre-rebalance weights
    annual_returns   calendar-year total returns

On-disk layout of PortfolioAnalytics.save(directory):

    manifest.json               model name, optimizer description, backtest config,
                                data provenance, package version, creation time
                                (written last: its presence marks a complete save)
    summary.csv                 metric, value
    timeseries.parquet
    rebalances.parquet
    weights.parquet
    pre_rebalance_weights.parquet
    annual_returns.csv
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import drrp
from drrp.backtest.results import BacktestResult
from drrp.core.estimation import weighted_covariance
from drrp.core.risk import portfolio_variance, risk_contribution_cv
from drrp.metrics.performance import (
    annualized_mean,
    annualized_volatility,
    cagr,
    drawdown_series,
    geometric_excess_return,
    sharpe_ratio,
)

SUMMARY_METRICS = (
    "Ann. excess return, arith. (%)",
    "Ann. excess return, geom. (%)",
    "Ann. volatility (%)",
    "Sharpe ratio",
    "CAGR (%)",
    "Max drawdown (%)",
    "Final wealth",
    "Avg. turnover",
    "Avg. ex-post CV",
    "Avg. ex-ante CV",
    "Periods",
    "Rebalances",
    "Failures",
    "Avg. solve time (s)",
)


def safe_name(name: str) -> str:
    """Return a filesystem-safe version of a model name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "model"


def _safe_cv(weights: pd.Series, cov: pd.DataFrame) -> float:
    """Risk-contribution CV, or NaN when the portfolio variance is not positive."""
    if portfolio_variance(weights, cov) <= 0.0:
        return np.nan
    return risk_contribution_cv(weights, cov)


def compute_summary(
    timeseries: pd.DataFrame,
    rebalances: pd.DataFrame,
    periods_per_year: int,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> pd.Series:
    """Compute the summary metrics over an optional sub-period.

    Args:
        timeseries: Per-period frame with columns "return" and "risk_free".
        rebalances: Per-rebalance frame with "turnover", "from_cash", "ex_post_cv",
            "ex_ante_cv", "status" and "solve_time".
        periods_per_year: Annualization factor.
        start: Sub-period start (inclusive).
        end: Sub-period end (inclusive).

    Returns:
        Series indexed by SUMMARY_METRICS. Wealth and drawdown are re-based at the
        sub-period start.

    Raises:
        ValueError: If the sub-period contains no periods.
    """
    ts = timeseries
    if start is not None:
        ts = ts.loc[ts.index >= pd.Timestamp(start)]
    if end is not None:
        ts = ts.loc[ts.index <= pd.Timestamp(end)]
    if ts.empty:
        raise ValueError(f"No periods between {start} and {end}.")
    total = ts["return"]
    rf = ts["risk_free"]
    excess = total - rf
    reb = rebalances.loc[(rebalances.index >= ts.index[0]) & (rebalances.index <= ts.index[-1])]
    traded = reb.loc[~reb["from_cash"].astype(bool)]
    values = {
        "Ann. excess return, arith. (%)": 100 * annualized_mean(excess, periods_per_year),
        "Ann. excess return, geom. (%)": 100 * geometric_excess_return(total, rf, periods_per_year),
        "Ann. volatility (%)": 100 * annualized_volatility(excess, periods_per_year),
        "Sharpe ratio": sharpe_ratio(excess, periods_per_year),
        "CAGR (%)": 100 * cagr(total, periods_per_year),
        "Max drawdown (%)": 100 * float(drawdown_series(total).min()),
        "Final wealth": float(np.prod(1.0 + total.to_numpy())),
        "Avg. turnover": float(traded["turnover"].mean()) if len(traded) else np.nan,
        "Avg. ex-post CV": float(reb["ex_post_cv"].mean()) if len(reb) else np.nan,
        "Avg. ex-ante CV": float(reb["ex_ante_cv"].mean()) if len(reb) else np.nan,
        "Periods": float(len(ts)),
        "Rebalances": float(len(reb)),
        "Failures": float((reb["status"] == "failed").sum()) if len(reb) else 0.0,
        "Avg. solve time (s)": float(reb["solve_time"].mean()) if len(reb) else np.nan,
    }
    return pd.Series(values, name="value").reindex(list(SUMMARY_METRICS))


@dataclass
class PortfolioAnalytics:
    """Standard analytics for one model; see the module docstring for contents.

    Args:
        name: Model name.
        summary: Full-period summary metrics (indexed by SUMMARY_METRICS).
        timeseries: Per-period return, risk_free, excess_return, wealth, drawdown.
        rebalances: Per-rebalance analytics and solver diagnostics.
        weights: Target weights per rebalance.
        pre_rebalance_weights: Drifted weights just before each rebalance.
        annual_returns: Calendar-year total returns.
        metadata: Manifest (optimizer, config, data provenance, versions).
    """

    name: str
    summary: pd.Series
    timeseries: pd.DataFrame
    rebalances: pd.DataFrame
    weights: pd.DataFrame
    pre_rebalance_weights: pd.DataFrame
    annual_returns: pd.Series
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def periods_per_year(self) -> int:
        """Annualization factor recorded in the backtest config."""
        return int(self.metadata.get("config", {}).get("periods_per_year", 52))

    @property
    def wealth(self) -> pd.Series:
        """Cumulative wealth (start = 1)."""
        return self.timeseries["wealth"].rename(self.name)

    @property
    def returns(self) -> pd.Series:
        """Per-period total returns."""
        return self.timeseries["return"].rename(self.name)

    @property
    def excess_returns(self) -> pd.Series:
        """Per-period excess returns."""
        return self.timeseries["excess_return"].rename(self.name)

    def summarize(
        self, start: pd.Timestamp | str | None = None, end: pd.Timestamp | str | None = None
    ) -> pd.Series:
        """Summary metrics over a sub-period (re-based at the sub-period start)."""
        return compute_summary(
            self.timeseries, self.rebalances, self.periods_per_year, start, end
        ).rename(self.name)

    def save(self, directory: Path | str, overwrite: bool = False) -> Path:
        """Write the analytics to a directory (layout in the module docstring).

        Args:
            directory: Target directory; created if missing.
            overwrite: If False, refuse to write into a non-empty directory.

        Returns:
            The directory written to.

        Raises:
            FileExistsError: If the directory is non-empty and overwrite is False.
        """
        directory = Path(directory)
        if directory.exists() and any(directory.iterdir()) and not overwrite:
            raise FileExistsError(
                f"{directory} is not empty; pass overwrite=True to replace files."
            )
        directory.mkdir(parents=True, exist_ok=True)
        # The manifest is the completion marker: remove it before rewriting data files and
        # write it last (atomically), so a crash never leaves a manifest over partial data.
        manifest = directory / "manifest.json"
        if manifest.exists():
            manifest.unlink()
        self.summary.rename("value").rename_axis("metric").to_csv(directory / "summary.csv")
        self.timeseries.to_parquet(directory / "timeseries.parquet")
        self.rebalances.to_parquet(directory / "rebalances.parquet")
        self.weights.to_parquet(directory / "weights.parquet")
        self.pre_rebalance_weights.to_parquet(directory / "pre_rebalance_weights.parquet")
        self.annual_returns.rename("return").rename_axis("year").to_csv(
            directory / "annual_returns.csv"
        )
        tmp = directory / "manifest.json.tmp"
        tmp.write_text(
            json.dumps({"name": self.name, **self.metadata}, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(tmp, manifest)
        return directory

    @classmethod
    def load(cls, directory: Path | str) -> PortfolioAnalytics:
        """Load analytics previously written by save().

        Args:
            directory: Directory containing manifest.json and the data files.

        Returns:
            PortfolioAnalytics.

        Raises:
            FileNotFoundError: If manifest.json is missing.
        """
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"No manifest.json in {directory}.")
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        name = metadata.pop("name")
        summary = (
            pd.read_csv(directory / "summary.csv", index_col="metric")["value"]
            .rename(name)
            .rename_axis(None)
        )
        annual = pd.read_csv(directory / "annual_returns.csv", index_col="year")["return"]
        return cls(
            name=name,
            summary=summary,
            timeseries=pd.read_parquet(directory / "timeseries.parquet"),
            rebalances=pd.read_parquet(directory / "rebalances.parquet"),
            weights=pd.read_parquet(directory / "weights.parquet"),
            pre_rebalance_weights=pd.read_parquet(directory / "pre_rebalance_weights.parquet"),
            annual_returns=annual,
            metadata=metadata,
        )


def compute_analytics(
    result: BacktestResult,
    estimation_returns: pd.DataFrame,
    cv_horizon: int = 52,
    metadata: dict[str, Any] | None = None,
) -> PortfolioAnalytics:
    """Compute the standard analytics for a backtest result.

    Args:
        result: Backtest result for one model.
        estimation_returns: Asset returns the optimizer was estimated on (typically
            excess returns), covering the estimation windows and the out-of-sample period.
        cv_horizon: Look-ahead periods for the ex-post CV (52 weeks, as in the paper).
        metadata: Extra manifest entries (optimizer description, data provenance).

    Returns:
        PortfolioAnalytics.
    """
    cfg = result.config
    lookback = cfg.lookback
    timeseries = pd.DataFrame(
        {
            "return": result.returns,
            "risk_free": result.risk_free,
            "excess_return": result.returns - result.risk_free,
        }
    )
    timeseries["wealth"] = (1.0 + timeseries["return"]).cumprod()
    timeseries["drawdown"] = drawdown_series(timeseries["return"])
    timeseries.index.name = "date"

    index = estimation_returns.index
    rows = []
    for date, weights in result.weights.iterrows():
        pos = index.get_loc(date)
        window = estimation_returns.iloc[pos - lookback : pos][weights.index]
        cov_ante = weighted_covariance(window)
        future = estimation_returns.iloc[pos : pos + cv_horizon][weights.index]
        ex_post = (
            _safe_cv(weights, weighted_covariance(future))
            if len(future) >= max(2, cv_horizon // 2)
            else np.nan
        )
        rows.append(
            {
                "date": date,
                "turnover": float(result.turnover.loc[date]),
                "from_cash": bool(result.pre_rebalance_weights.loc[date].sum() == 0),
                "ex_ante_volatility": float(
                    np.sqrt(portfolio_variance(weights, cov_ante) * cfg.periods_per_year)
                ),
                "ex_ante_cv": _safe_cv(weights, cov_ante),
                "ex_post_cv": ex_post,
            }
        )
    rebalances = pd.DataFrame(rows).set_index("date").join(result.diagnostics, how="left")
    annual = (1.0 + timeseries["return"]).groupby(timeseries.index.year).prod() - 1.0
    annual.index.name = "year"

    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "drrp_version": drrp.__version__,
        "config": {
            k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in asdict(cfg).items()
        },
        "period": {
            "start": str(timeseries.index[0].date()),
            "end": str(timeseries.index[-1].date()),
        },
        **(metadata or {}),
    }
    summary = compute_summary(timeseries, rebalances, cfg.periods_per_year).rename(result.name)
    return PortfolioAnalytics(
        name=result.name,
        summary=summary,
        timeseries=timeseries,
        rebalances=rebalances,
        weights=result.weights,
        pre_rebalance_weights=result.pre_rebalance_weights,
        annual_returns=annual,
        metadata=manifest,
    )
