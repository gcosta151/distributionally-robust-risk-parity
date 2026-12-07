"""Tests for per-model analytics (compute / save / load) and the comparison module."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from drrp.backtest.analytics import SUMMARY_METRICS, PortfolioAnalytics  # noqa: E402
from drrp.backtest.engine import BacktestConfig, Backtester  # noqa: E402
from drrp.comparison import ModelComparison  # noqa: E402
from drrp.metrics.performance import cagr, geometric_excess_return, sharpe_ratio  # noqa: E402
from drrp.optimizers.base import FunctionOptimizer  # noqa: E402
from drrp.optimizers.heuristics import EqualWeight, InverseVolatility  # noqa: E402
from drrp.optimizers.risk_parity import NominalRiskParity  # noqa: E402


@pytest.fixture
def backtester(weekly_panel) -> Backtester:
    returns, rf = weekly_panel
    return Backtester(
        returns, rf, BacktestConfig(start="2000-01-01"), metadata={"source": "synthetic"}
    )


@pytest.fixture
def results(backtester: Backtester):
    return backtester.run_many([NominalRiskParity(), EqualWeight(), InverseVolatility()])


def test_summary_contents_match_primitives(results) -> None:
    a = results["NominalRP"].analytics
    assert list(a.summary.index) == list(SUMMARY_METRICS)
    ppy = 52
    assert a.summary["Sharpe ratio"] == pytest.approx(sharpe_ratio(a.excess_returns, ppy))
    assert a.summary["CAGR (%)"] == pytest.approx(100 * cagr(a.returns, ppy))
    geo = geometric_excess_return(a.returns, a.timeseries["risk_free"], ppy)
    assert a.summary["Ann. excess return, geom. (%)"] == pytest.approx(100 * geo)
    assert a.summary["Final wealth"] == pytest.approx(a.wealth.iloc[-1])
    assert (a.timeseries["drawdown"] <= 0).all()
    assert a.rebalances["ex_post_cv"].notna().sum() >= len(a.rebalances) - 1
    assert a.metadata["optimizer"]["class"] == "NominalRiskParity"
    assert a.metadata["data"] == {"source": "synthetic"}


def test_annual_returns_compound_to_total(results) -> None:
    a = results["EqualWeight"].analytics
    assert np.prod(1 + a.annual_returns) == pytest.approx(a.wealth.iloc[-1])


def test_subperiod_summary_rebases(results) -> None:
    a = results["EqualWeight"].analytics
    sub = a.summarize(start="2002-01-01", end="2003-12-31")
    r = a.returns.loc["2002-01-01":"2003-12-31"]
    assert sub["Final wealth"] == pytest.approx(np.prod(1 + r))
    assert sub["Periods"] == len(r)


def test_save_load_roundtrip_and_guards(results, tmp_path) -> None:
    a = results["NominalRP"].analytics
    a.save(tmp_path / "rp")
    b = PortfolioAnalytics.load(tmp_path / "rp")
    pd.testing.assert_series_equal(a.summary, b.summary, check_names=False)
    pd.testing.assert_frame_equal(a.timeseries, b.timeseries, check_freq=False)
    pd.testing.assert_frame_equal(a.weights, b.weights, check_freq=False)
    assert b.metadata["optimizer"]["params"]["kappa"] == 1.0
    with pytest.raises(FileExistsError):
        a.save(tmp_path / "rp")
    a.save(tmp_path / "rp", overwrite=True)


def test_backtester_optional_analytics_and_saving(backtester, tmp_path) -> None:
    res = backtester.run(EqualWeight(), analytics=False)
    assert res.analytics is None
    with pytest.raises(ValueError, match="analytics=True"):
        backtester.run(EqualWeight(), analytics=False, save_to=tmp_path)
    backtester.run(EqualWeight(name="Equal weight / v1"), save_to=tmp_path)
    assert (tmp_path / "Equal_weight_v1" / "manifest.json").is_file()


def test_parallel_matches_sequential(backtester) -> None:
    opts = [NominalRiskParity(), EqualWeight()]
    seq = backtester.run_many(opts)
    par = backtester.run_many(opts, n_jobs=2)
    for name in seq:
        pd.testing.assert_series_equal(seq[name].returns, par[name].returns)


def test_comparison_tables(results, tmp_path) -> None:
    cmp = ModelComparison.from_results(results)
    assert cmp.names == ["NominalRP", "EqualWeight", "InverseVol"]
    table = cmp.summary_table()
    assert table.shape == (len(SUMMARY_METRICS), 3)
    sub = cmp.summary_table(start="2001-01-01", end="2004-12-31", metrics=["Sharpe ratio"])
    assert sub.loc["Sharpe ratio", "EqualWeight"] == pytest.approx(
        results["EqualWeight"].analytics.summarize("2001-01-01", "2004-12-31")["Sharpe ratio"]
    )
    diff = cmp.difference_table("NominalRP")
    assert list(diff.columns) == ["EqualWeight", "InverseVol"]
    rel = cmp.relative_wealth_table("NominalRP")
    wealth = cmp.wealth_table()
    np.testing.assert_allclose(
        rel["EqualWeight"], 100 * (wealth["EqualWeight"] / wealth["NominalRP"] - 1)
    )
    assert cmp.annual_returns_table().shape[1] == 3
    assert cmp.rebalance_table("turnover").shape[1] == 3
    with pytest.raises(KeyError):
        cmp.summary_table(metrics=["Alpha"])
    md = cmp.to_markdown(table.loc[["Sharpe ratio"]])
    assert md.startswith("|") and "Sharpe ratio" in md
    piped = cmp.to_markdown(pd.DataFrame({"max |dx|": [1.0]}, index=["a|b"]))
    assert r"max \|dx\|" in piped and r"a\|b" in piped
    cmp.export_table(table, tmp_path / "t.md")
    cmp.export_table(table, tmp_path / "t.csv")
    with pytest.raises(ValueError):
        cmp.export_table(table, tmp_path / "t.xlsx")


def test_comparison_from_directory_and_plots(backtester, tmp_path) -> None:
    backtester.run_many([NominalRiskParity(), EqualWeight()], save_to=tmp_path / "models")
    cmp = ModelComparison.from_directory(tmp_path / "models", names=["NominalRP", "EqualWeight"])
    assert cmp.names == ["NominalRP", "EqualWeight"]
    figs = tmp_path / "figs"
    cmp.plot_wealth(path=figs / "w.png")
    cmp.plot_relative_wealth("NominalRP", path=figs / "rw.png")
    cmp.plot_relative_wealth_grid("NominalRP", {"all": ["EqualWeight"]}, path=figs / "grid.png")
    cmp.plot_drawdowns(path=figs / "dd.png")
    cmp.plot_metric("Sharpe ratio", path=figs / "sharpe.png")
    cmp.plot_rebalance_metric("turnover", path=figs / "to.png")
    cmp.plot_weights("NominalRP", path=figs / "weights.png")
    assert len(list(figs.glob("*.png"))) == 7
    with pytest.raises(FileNotFoundError):
        ModelComparison.from_directory(tmp_path / "models", names=["Missing"])


def test_groups_and_palette_limit(backtester) -> None:
    opts = [
        FunctionOptimizer(f"EW{i}", lambda p: pd.Series(1 / p.n_assets, index=p.assets))
        for i in range(9)
    ]
    for i, opt in enumerate(opts):
        opt.params = {"family": "ew", "variant": i % 3}
    cmp = ModelComparison.from_results(backtester.run_many(opts))
    assert cmp.groups_by("variant") == {
        "0": ["EW0", "EW3", "EW6"],
        "1": ["EW1", "EW4", "EW7"],
        "2": ["EW2", "EW5", "EW8"],
    }
    with pytest.raises(ValueError, match="exceed"):
        cmp.plot_wealth()
    cmp.select(["EW0", "EW1"]).plot_wealth()
