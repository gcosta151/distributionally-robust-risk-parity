"""CVXPY variables with pandas labels."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd


class IndexedVariable:
    """A CVXPY optimization variable with a named pandas index.

    Wraps a cp.Variable so that subsets can be selected by label rather than by
    integer position, and results can be retrieved as a pandas Series.

    Args:
        index: Labels for each element of the variable.
        nonneg: If True, constrain all elements to be non-negative.
        name: Optional CVXPY variable name (useful when debugging problems).
    """

    def __init__(self, index: pd.Index, nonneg: bool = False, name: str | None = None) -> None:
        if pd.Index(index).has_duplicates:
            raise ValueError("IndexedVariable index has duplicate labels.")
        self.index = pd.Index(index)
        self.variable = cp.Variable(len(self.index), nonneg=nonneg, name=name)

    def __len__(self) -> int:
        return len(self.index)

    @property
    def values(self) -> np.ndarray | None:
        """Raw numpy array of solved values, or None if not yet solved."""
        return self.variable.value

    @property
    def series(self) -> pd.Series:
        """Solved values as a pandas Series; returns NaN entries before solving."""
        if self.variable.value is None:
            return pd.Series(np.nan, index=self.index)
        return pd.Series(np.asarray(self.variable.value, dtype=float), index=self.index)

    def select_expr(self, idx: pd.Index | list) -> cp.Expression:
        """Return a CVXPY expression selecting the elements at the given labels.

        Args:
            idx: Labels to select; must be a subset of this variable's index.

        Returns:
            CVXPY expression over the selected positions.

        Raises:
            KeyError: If any label in idx is not present in this variable's index.
        """
        missing_idx = set(idx) - set(self.index)
        if missing_idx:
            raise KeyError(f"Index {missing_idx} not found in variable index.")
        positions = self.index.get_indexer(idx)
        return self.variable[positions]
