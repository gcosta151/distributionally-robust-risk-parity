"""Tests for the rebalance schedule, the backtest engine and performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drrp.backtest.engine import BacktestConfig, Backtester, BacktestError
from drrp.backtest.schedule import rebalance_dates
from drrp.metrics.performance import (
    annualized_mean,
    cagr,
    geometric_excess_return,
    max_drawdown,
    sharpe_ratio,
)
from drrp.optimizers.base import AllocationProblem, OptimizationError, Optimizer
from drrp.optimizers.heuristics import EqualWeight
from drrp.optimizers.risk_parity import NominalRiskParity


class RecordingOptimizer(Optimizer):
    """Equal weight, but records every problem it receives."""

    def __init__(self) -> None:
        super().__init__("Recorder")
        self.problems: list[AllocationProblem] = []

    def _solve(self, problem):
        self.problems.append(problem)
        return pd.Series(1.0 / problem.n_assets, index=problem.assets), {}


class FailingOptimizer(Optimizer):
    """Fails on every call after the first."""

    def __init__(self) -> None:
        super().__init__("Failing")
        self.calls = 0

    def _solve(self, problem):
        self.calls += 1
        if self.calls > 1:
            raise OptimizationError("synthetic failure")
        return pd.Series(1.0 / problem.n_assets, index=problem.assets), {}


def test_schedule_semiannual() -> None:
    idx = pd.date_range("1999-06-04", "2001-12-28", freq="W-FRI")
    dates = rebalance_dates(idx, "2000-01-01")
    expected = ["2000-01-07", "2000-07-07", "2001-01-05", "2001-07-06"]
    assert [d.strftime("%Y-%m-%d") for d in dates] == expected


def test_window_is_strictly_before_rebalance(weekly_panel) -> None:
    returns, rf = weekly_panel
    rec = RecordingOptimizer()
    bt = Backtester(returns, rf, BacktestConfig(start="2000-01-01", lookback=104))
    bt.run(rec)
    for problem in rec.problems:
        window = problem.returns
        assert len(window) == 104
        assert window.index[-1] < problem.rebalance_date
        next_pos = returns.index.get_loc(window.index[-1]) + 1
        assert returns.index[next_pos] == problem.rebalance_date
        expected = returns.loc[window.index].sub(rf.loc[window.index], axis=0)
        pd.testing.assert_frame_equal(window, expected)


def test_buy_and_hold_drift_and_turnover() -> None:
    idx = pd.date_range("2000-01-07", periods=30, freq="W-FRI")
    returns = pd.DataFrame({"A": 0.10, "B": 0.0}, index=idx)
    cfg = BacktestConfig(start=idx[4], lookback=4, rebalance_months=(1,))
    result = Backtester(returns, None, cfg).run(EqualWeight())
    assert len(result.weights) == 1  # single rebalance: weights drift for the whole sample
    w_a = 0.5
    for k, r in enumerate(result.returns):
        assert r == pytest.approx(w_a * 0.10, rel=1e-12), k
        w_a = w_a * 1.1 / (w_a * 1.1 + (1 - w_a))
    assert result.turnover.iloc[0] == pytest.approx(1.0)  # initial allocation from cash


def test_turnover_against_drifted_weights() -> None:
    idx = pd.date_range("1999-11-05", "2000-08-25", freq="W-FRI")
    returns = pd.DataFrame({"A": 0.01, "B": -0.01}, index=idx)
    result = Backtester(returns, None, BacktestConfig(start="2000-01-01", lookback=4)).run(
        EqualWeight()
    )
    pre = result.pre_rebalance_weights.iloc[1]
    assert pre["A"] > 0.5
    assert result.turnover.iloc[1] == pytest.approx(np.abs(pre - 0.5).sum())
    assert result.analytics.summary["Avg. turnover"] == pytest.approx(result.turnover.iloc[1])


def test_transaction_costs_reduce_rebalance_period_return() -> None:
    idx = pd.date_range("2000-01-07", periods=10, freq="W-FRI")
    returns = pd.DataFrame({"A": 0.01, "B": 0.01}, index=idx)
    cfg = BacktestConfig(start=idx[4], lookback=4, transaction_cost_bps=10)
    result = Backtester(returns, None, cfg).run(EqualWeight())
    assert result.returns.iloc[0] == pytest.approx(0.01 - 1.0 * 10 / 1e4)
    assert result.returns.iloc[1] == pytest.approx(0.01)


def test_failure_policies(weekly_panel) -> None:
    returns, rf = weekly_panel
    with pytest.raises(BacktestError, match="synthetic failure"):
        Backtester(returns, rf, BacktestConfig(start="2000-01-01")).run(FailingOptimizer())
    result = Backtester(returns, rf, BacktestConfig(start="2000-01-01", on_failure="previous")).run(
        FailingOptimizer()
    )
    assert (result.diagnostics["status"] == "failed").sum() == len(result.weights) - 1
    assert (result.diagnostics["fallback"].iloc[1:] == "previous").all()


def test_not_enough_history_raises(weekly_panel) -> None:
    returns, rf = weekly_panel
    with pytest.raises(ValueError, match="lookback"):
        Backtester(returns, rf, BacktestConfig(start="1997-01-01", lookback=104))


def test_misaligned_risk_free_raises(weekly_panel) -> None:
    returns, rf = weekly_panel
    with pytest.raises(ValueError):
        Backtester(returns, rf.iloc[1:], BacktestConfig(start="2000-01-01"))


def test_end_to_end_risk_parity_backtest(weekly_panel) -> None:
    returns, rf = weekly_panel
    bt = Backtester(returns, rf, BacktestConfig(start="2000-01-01"))
    results = bt.run_many([NominalRiskParity(), EqualWeight()])
    assert list(results) == ["NominalRP", "EqualWeight"]
    assert (results["NominalRP"].diagnostics["erc_cv"] < 1e-10).all()
    assert results["NominalRP"].analytics.summary["Rebalances"] == len(bt.rebalance_dates)
    assert results["NominalRP"].analytics.summary["Avg. ex-ante CV"] < 1e-10
    with pytest.raises(ValueError, match="unique"):
        bt.run_many([EqualWeight(), EqualWeight()])


def test_metric_formulas() -> None:
    r = pd.Series([0.01, -0.02, 0.03, 0.0])
    assert annualized_mean(r, 52) == pytest.approx(r.mean() * 52)
    assert sharpe_ratio(r, 52) == pytest.approx(r.mean() * 52 / (r.std(ddof=1) * np.sqrt(52)))
    assert cagr(r, 4) == pytest.approx(1.01 * 0.98 * 1.03 * 1.0 - 1)
    assert max_drawdown(r) == pytest.approx(0.98 - 1)
    assert max_drawdown(pd.Series([0.1, 0.1])) == pytest.approx(0.0)
    rf = pd.Series([0.001] * 4)
    expected = (1.01 * 0.98 * 1.03) / 1.001**4 - 1
    assert geometric_excess_return(r, rf, 4) == pytest.approx(expected)
