"""Container for the output of a single-strategy backtest."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from drrp.backtest.analytics import PortfolioAnalytics
    from drrp.backtest.engine import BacktestConfig


@dataclass
class BacktestResult:
    """Output of a walk-forward backtest for one strategy.

    Args:
        name: Strategy name.
        returns: Per-period total portfolio returns (net of transaction costs).
        risk_free: Per-period risk-free returns over the same dates.
        weights: Target weights set at each rebalance (rebalance dates x assets).
        pre_rebalance_weights: Drifted weights held just before each rebalance.
        turnover: Sum of absolute weight changes at each rebalance.
        diagnostics: Per-rebalance solver diagnostics (status, solve time, fallback flag,
            error message, and scalar entries of Solution.info).
        config: Backtest configuration used.
        analytics: Standard analytics (see drrp.backtest.analytics), if computed.
    """

    name: str
    returns: pd.Series
    risk_free: pd.Series
    weights: pd.DataFrame
    pre_rebalance_weights: pd.DataFrame
    turnover: pd.Series
    diagnostics: pd.DataFrame
    config: BacktestConfig
    analytics: PortfolioAnalytics | None = None

    @property
    def excess_returns(self) -> pd.Series:
        """Per-period portfolio returns in excess of the risk-free rate."""
        return (self.returns - self.risk_free).rename(self.name)

    def wealth(self, initial: float = 1.0) -> pd.Series:
        """Cumulative wealth from compounding total returns.

        Args:
            initial: Starting wealth.

        Returns:
            Wealth series indexed by period end.
        """
        return (initial * (1.0 + self.returns).cumprod()).rename(self.name)
