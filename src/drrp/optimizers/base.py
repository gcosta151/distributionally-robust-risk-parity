"""Optimizer interface shared by every allocation method.

The backtester only ever calls Optimizer.solve(problem) -> Solution. Any allocation
method (a CVXPY model, an iterative algorithm such as SCP-PGA, or a heuristic such as
equal weighting) plugs in by subclassing Optimizer and implementing _solve. The base
class times the call and validates the output (labels, finiteness, long-only budget),
so every method is held to the same guard rails.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from drrp.utils.validation import check_finite, check_index, check_simplex


class OptimizationError(RuntimeError):
    """Raised when an optimizer fails to produce valid portfolio weights."""


@dataclass(frozen=True)
class AllocationProblem:
    """Inputs available to an optimizer at a rebalance date.

    Args:
        returns: Estimation window of returns (scenarios x assets). Rows are ordered
            in time and contain only information available before the rebalance.
        rebalance_date: Date at which the portfolio is formed (for logging).
        prev_weights: Drifted weights held just before rebalancing (None at inception).
    """

    returns: pd.DataFrame
    rebalance_date: pd.Timestamp | None = None
    prev_weights: pd.Series | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.returns, pd.DataFrame):
            raise TypeError(f"returns must be a DataFrame, got {type(self.returns).__name__}.")
        if self.returns.empty:
            raise ValueError("returns is empty.")
        if self.returns.columns.has_duplicates:
            raise ValueError("returns has duplicate asset labels.")
        check_finite("returns", self.returns)
        if self.prev_weights is not None:
            check_index("prev_weights", self.returns.columns, self.prev_weights.index)
            check_finite("prev_weights", self.prev_weights)

    @property
    def assets(self) -> pd.Index:
        """Asset labels."""
        return self.returns.columns

    @property
    def n_assets(self) -> int:
        """Number of assets n."""
        return self.returns.shape[1]

    @property
    def n_scenarios(self) -> int:
        """Number of scenarios T in the estimation window."""
        return self.returns.shape[0]


@dataclass
class Solution:
    """Output of an optimizer.

    Args:
        weights: Long-only, fully invested weights indexed by asset.
        status: Solver or algorithm status (e.g. "optimal").
        solve_time: Wall-clock seconds spent in Optimizer.solve.
        info: Method-specific diagnostics (iterations, residuals, objective, ...).
    """

    weights: pd.Series
    status: str = "optimal"
    solve_time: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


class Optimizer(ABC):
    """Abstract base class for allocation methods.

    Args:
        name: Display name used in backtest results; must be unique within a run.
        weight_tol: Tolerance for the long-only and budget checks on the output.
    """

    def __init__(self, name: str, weight_tol: float = 1e-8) -> None:
        if not name:
            raise ValueError("Optimizer name must be a non-empty string.")
        self.name = name
        self.weight_tol = weight_tol

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable description (class, name and parameters).

        Subclasses expose their parameters through a `params` dict attribute.
        """
        params = getattr(self, "params", {})
        return {"class": type(self).__name__, "name": self.name, "params": dict(params)}

    def solve(self, problem: AllocationProblem) -> Solution:
        """Compute portfolio weights for an allocation problem.

        Args:
            problem: Inputs available at the rebalance date.

        Returns:
            Validated Solution.

        Raises:
            OptimizationError: If the method fails or returns invalid weights.
        """
        start = time.perf_counter()
        weights, info = self._solve(problem)
        elapsed = time.perf_counter() - start

        if not isinstance(weights, pd.Series):
            raise OptimizationError(
                f"{self.name} returned {type(weights).__name__}; expected a pandas Series."
            )
        try:
            check_index(f"{self.name} weights", problem.assets, weights.index)
            weights = weights.reindex(problem.assets).astype(float)
            check_simplex(f"{self.name} weights", weights, tol=self.weight_tol)
        except ValueError as exc:
            raise OptimizationError(str(exc)) from exc

        info = dict(info)
        status = str(info.pop("status", "optimal"))
        return Solution(weights=weights, status=status, solve_time=elapsed, info=info)

    @abstractmethod
    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        """Method-specific solve; return (weights, info). Implemented by subclasses."""


class FunctionOptimizer(Optimizer):
    """Wrap a plain function problem -> weights as an Optimizer.

    Useful for quick heuristics without writing a class.

    Args:
        name: Display name.
        func: Callable mapping an AllocationProblem to a weights Series.
    """

    def __init__(self, name: str, func: Callable[[AllocationProblem], pd.Series]) -> None:
        super().__init__(name)
        self.func = func

    def _solve(self, problem: AllocationProblem) -> tuple[pd.Series, dict[str, Any]]:
        return self.func(problem), {}
