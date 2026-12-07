"""Walk-forward backtest engine.

At each rebalance date the engine passes the trailing estimation window (strictly
before the rebalance period) to an Optimizer, then holds the resulting portfolio as
buy-and-hold until the next rebalance, so that weights drift with realized returns.
The engine knows nothing about how weights are computed.

Timing convention: returns are indexed by period end. The portfolio formed at
rebalance date t (a period end) is estimated on periods t-L, ..., t-1 and earns the
return of period t onwards; i.e. it is formed at the start of period t using only
information available at the end of period t-1.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from drrp.backtest.analytics import compute_analytics, safe_name
from drrp.backtest.results import BacktestResult
from drrp.backtest.schedule import rebalance_dates
from drrp.optimizers.base import AllocationProblem, OptimizationError, Optimizer, Solution
from drrp.utils.validation import check_datetime_index, check_finite, check_index

logger = logging.getLogger(__name__)

FailurePolicy = Literal["raise", "previous", "equal_weight"]


class BacktestError(RuntimeError):
    """Raised when a backtest cannot proceed (e.g. optimizer failure under 'raise')."""


@dataclass(frozen=True)
class BacktestConfig:
    """Configuration of a walk-forward backtest.

    Args:
        start: First out-of-sample date (first rebalance is the first period >= start).
        end: Last out-of-sample date (inclusive); None uses all available data.
        lookback: Number of periods in the estimation window (104 weeks = 2 years).
        rebalance_months: Calendar months in which to rebalance ((1, 7) = semiannual).
        estimate_on: Returns passed to the optimizer: "excess" (default, as in the paper)
            or "total".
        transaction_cost_bps: Proportional cost per unit of turnover, in basis points,
            deducted from the return of the rebalance period.
        on_failure: What to do if an optimizer raises OptimizationError: "raise"
            (default; stop the backtest), "previous" (keep drifted weights), or
            "equal_weight". Fallbacks are always recorded in the diagnostics.
        periods_per_year: Annualization factor of the return frequency.
    """

    start: pd.Timestamp | str
    end: pd.Timestamp | str | None = None
    lookback: int = 104
    rebalance_months: tuple[int, ...] = (1, 7)
    estimate_on: Literal["excess", "total"] = "excess"
    transaction_cost_bps: float = 0.0
    on_failure: FailurePolicy = "raise"
    periods_per_year: int = 52

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", pd.Timestamp(self.start))
        if self.end is not None:
            object.__setattr__(self, "end", pd.Timestamp(self.end))
        object.__setattr__(self, "rebalance_months", tuple(self.rebalance_months))
        if self.lookback < 2:
            raise ValueError(f"lookback must be >= 2, got {self.lookback}.")
        if self.estimate_on not in ("excess", "total"):
            raise ValueError(f"estimate_on must be 'excess' or 'total', got {self.estimate_on!r}.")
        if self.transaction_cost_bps < 0:
            raise ValueError("transaction_cost_bps must be non-negative.")
        if self.on_failure not in ("raise", "previous", "equal_weight"):
            raise ValueError(f"Unknown on_failure policy {self.on_failure!r}.")
        if self.periods_per_year < 1:
            raise ValueError("periods_per_year must be positive.")


class Backtester:
    """Walk-forward backtester that accepts any Optimizer.

    Args:
        returns: Total simple returns (DatetimeIndex x assets), in decimals.
        risk_free: Risk-free simple return per period, indexed like returns; None
            means zero.
        config: Backtest configuration.
        metadata: Data provenance recorded in every model's analytics manifest
            (e.g. MarketData.metadata).
        cv_horizon: Look-ahead periods for the ex-post CV in the analytics.

    Raises:
        ValueError: If inputs are misaligned, non-finite, or there is not enough
            history before the first rebalance.
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        risk_free: pd.Series | None,
        config: BacktestConfig,
        metadata: dict[str, Any] | None = None,
        cv_horizon: int = 52,
    ) -> None:
        check_datetime_index("returns", returns.index)
        check_finite("returns", returns)
        if returns.columns.has_duplicates:
            raise ValueError("returns has duplicate asset labels.")
        if risk_free is None:
            risk_free = pd.Series(0.0, index=returns.index, name="RF")
        if not risk_free.index.equals(returns.index):
            raise ValueError("risk_free must be indexed exactly like returns.")
        check_finite("risk_free", risk_free)

        self.returns = returns.astype(float)
        self.risk_free = risk_free.astype(float)
        self.config = config
        self.metadata = dict(metadata or {})
        self.cv_horizon = int(cv_horizon)
        excess = self.returns.sub(self.risk_free, axis=0)
        self.estimation_returns = excess if config.estimate_on == "excess" else self.returns

        self.rebalance_dates = rebalance_dates(
            returns.index, config.start, config.end, config.rebalance_months
        )
        first_pos = returns.index.get_loc(self.rebalance_dates[0])
        if first_pos < config.lookback:
            raise ValueError(
                f"Only {first_pos} periods before the first rebalance "
                f"({self.rebalance_dates[0].date()}); lookback requires {config.lookback}."
            )
        end = config.end if config.end is not None else returns.index[-1]
        self.eval_index = returns.index[
            (returns.index >= self.rebalance_dates[0]) & (returns.index <= end)
        ]

    def run(
        self,
        optimizer: Optimizer,
        analytics: bool = True,
        save_to: Path | str | None = None,
        overwrite: bool = False,
    ) -> BacktestResult:
        """Run the walk-forward backtest for one optimizer.

        Args:
            optimizer: Allocation method.
            analytics: If True, compute the standard PortfolioAnalytics and attach them
                to the result (result.analytics).
            save_to: If given, save the analytics to save_to/<model name>/ (requires
                analytics=True).
            overwrite: Allow writing into an existing, non-empty model directory.

        Returns:
            BacktestResult with returns, weights, turnover, diagnostics (and analytics).

        Raises:
            BacktestError: If the optimizer fails and on_failure == "raise", or if a
                fallback is impossible.
            ValueError: If save_to is given with analytics=False.
        """
        if save_to is not None and not analytics:
            raise ValueError("save_to requires analytics=True.")
        result = self._simulate(optimizer)
        if analytics:
            result.analytics = compute_analytics(
                result,
                self.estimation_returns,
                cv_horizon=self.cv_horizon,
                metadata={"optimizer": optimizer.describe(), "data": self.metadata},
            )
            if save_to is not None:
                result.analytics.save(
                    Path(save_to) / safe_name(optimizer.name), overwrite=overwrite
                )
        return result

    def _simulate(self, optimizer: Optimizer) -> BacktestResult:
        """Walk-forward simulation for one optimizer (no analytics)."""
        cfg = self.config
        assets = self.returns.columns
        n = len(assets)
        all_index = self.returns.index
        asset_returns = self.returns.to_numpy()
        reb_set = set(self.rebalance_dates)
        cost_rate = cfg.transaction_cost_bps / 1e4

        held = np.zeros(n)
        invested = False
        port_returns = np.empty(len(self.eval_index))
        weights_rows, pre_rows, turnover_rows, diag_rows = [], [], [], []

        for k, date in enumerate(self.eval_index):
            pos = all_index.get_loc(date)
            cost = 0.0
            if date in reb_set:
                window = self.estimation_returns.iloc[pos - cfg.lookback : pos]
                prev = pd.Series(held, index=assets) if invested else None
                problem = AllocationProblem(returns=window, rebalance_date=date, prev_weights=prev)
                target, diag = self._solve_with_policy(optimizer, problem, held, invested)
                turnover = float(np.abs(target - held).sum())
                cost = turnover * cost_rate
                weights_rows.append(pd.Series(target, index=assets, name=date))
                pre_rows.append(pd.Series(held.copy(), index=assets, name=date))
                turnover_rows.append((date, turnover))
                diag_rows.append({"date": date, **diag})
                held = target.copy()
                invested = True

            r = asset_returns[pos]
            gross = float(held @ r)
            if 1.0 + gross <= 0.0:
                raise BacktestError(f"{optimizer.name}: portfolio wiped out on {date.date()}.")
            port_returns[k] = gross - cost
            grown = held * (1.0 + r)
            held = grown / grown.sum()

        def _frame(rows: list[pd.Series]) -> pd.DataFrame:
            frame = pd.DataFrame(rows)
            frame.index = pd.DatetimeIndex(frame.index, name="date")
            return frame

        diagnostics = pd.DataFrame(diag_rows).set_index("date")
        return BacktestResult(
            name=optimizer.name,
            returns=pd.Series(port_returns, index=self.eval_index, name=optimizer.name),
            risk_free=self.risk_free.reindex(self.eval_index),
            weights=_frame(weights_rows),
            pre_rebalance_weights=_frame(pre_rows),
            turnover=pd.Series(dict(turnover_rows), name="turnover").rename_axis("date"),
            diagnostics=diagnostics,
            config=cfg,
        )

    def run_many(
        self,
        optimizers: Sequence[Optimizer],
        analytics: bool = True,
        save_to: Path | str | None = None,
        overwrite: bool = False,
        n_jobs: int = 1,
    ) -> dict[str, BacktestResult]:
        """Run the backtest for several optimizers on identical inputs.

        Args:
            optimizers: Allocation methods; names must be unique (also after conversion
                to directory names).
            analytics: Compute PortfolioAnalytics for each model.
            save_to: If given, save each model's analytics to save_to/<model name>/.
            overwrite: Allow writing into existing, non-empty model directories.
            n_jobs: Number of parallel worker processes (joblib); 1 runs sequentially.

        Returns:
            Mapping from optimizer name to BacktestResult (in input order).

        Raises:
            ValueError: If optimizer names are not unique.
        """
        names = [opt.name for opt in optimizers]
        if len(set(names)) != len(names):
            raise ValueError(f"Optimizer names must be unique, got {names}.")
        if len({safe_name(n) for n in names}) != len(names):
            raise ValueError(
                f"Optimizer names collide after conversion to directory names: {names}."
            )
        if n_jobs == 1:
            outputs = []
            for opt in optimizers:
                logger.info("Running backtest for %s", opt.name)
                outputs.append(self.run(opt, analytics, save_to, overwrite))
        else:
            from joblib import Parallel, delayed

            outputs = Parallel(n_jobs=n_jobs)(
                delayed(self.run)(opt, analytics, save_to, overwrite) for opt in optimizers
            )
        return {res.name: res for res in outputs}

    def _solve_with_policy(
        self,
        optimizer: Optimizer,
        problem: AllocationProblem,
        held: np.ndarray,
        invested: bool,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Solve one rebalance, applying the configured failure policy."""
        date = problem.rebalance_date
        try:
            solution: Solution = optimizer.solve(problem)
        except OptimizationError as exc:
            policy = self.config.on_failure
            if policy == "raise":
                raise BacktestError(f"{optimizer.name} failed at {date.date()}: {exc}") from exc
            if policy == "previous":
                if not invested:
                    raise BacktestError(
                        f"{optimizer.name} failed at the first rebalance ({date.date()}); "
                        "no previous weights to fall back on."
                    ) from exc
                target = held.copy()
            else:
                target = np.full(problem.n_assets, 1.0 / problem.n_assets)
            logger.warning(
                "%s failed at %s (%s); fallback=%s", optimizer.name, date.date(), exc, policy
            )
            return target, {
                "status": "failed",
                "solve_time": np.nan,
                "fallback": policy,
                "message": str(exc),
            }

        check_index("solution weights", problem.assets, solution.weights.index)
        scalars = {
            key: value
            for key, value in solution.info.items()
            if isinstance(value, (int, float, str, bool, np.integer, np.floating))
        }
        diag = {
            "status": solution.status,
            "solve_time": solution.solve_time,
            "fallback": "",
            "message": "",
            **scalars,
        }
        return solution.weights.reindex(problem.assets).to_numpy(), diag
