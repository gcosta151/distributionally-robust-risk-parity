"""Performance metric primitives (single source of truth for the formulas).

Conventions: the arithmetic annualized excess return is the mean excess return per
period times periods_per_year; the geometric annualized excess return is
(1 + CAGR of total returns) / (1 + CAGR of the risk-free rate) - 1. Both are reported
because the paper's "annualized average excess return" is closer to the geometric
figure. Volatility is the sample standard deviation
of excess returns times sqrt(periods_per_year); the Sharpe ratio is the arithmetic
annualized excess return over volatility.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_mean(returns: pd.Series, periods_per_year: int) -> float:
    """Arithmetic mean return per period times periods_per_year."""
    return float(returns.mean() * periods_per_year)


def annualized_volatility(returns: pd.Series, periods_per_year: int) -> float:
    """Sample standard deviation per period times sqrt(periods_per_year)."""
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(excess_returns: pd.Series, periods_per_year: int) -> float:
    """Annualized mean excess return divided by annualized volatility."""
    vol = annualized_volatility(excess_returns, periods_per_year)
    return float(annualized_mean(excess_returns, periods_per_year) / vol) if vol > 0 else np.nan


def cagr(returns: pd.Series, periods_per_year: int) -> float:
    """Compound annual growth rate of total returns."""
    growth = float(np.prod(1.0 + returns.to_numpy()))
    return growth ** (periods_per_year / len(returns)) - 1.0


def geometric_excess_return(
    returns: pd.Series, risk_free: pd.Series, periods_per_year: int
) -> float:
    """Annualized geometric excess return, (1 + CAGR(returns)) / (1 + CAGR(rf)) - 1."""
    return (1.0 + cagr(returns, periods_per_year)) / (1.0 + cagr(risk_free, periods_per_year)) - 1.0


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown of cumulative wealth relative to its running peak (start at 1 counts)."""
    wealth = (1.0 + returns).cumprod()
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth.to_numpy()]))[1:]
    return pd.Series(wealth.to_numpy() / peak - 1.0, index=returns.index, name="drawdown")


def max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough decline of cumulative wealth (a non-positive number)."""
    return float(drawdown_series(returns).min())
