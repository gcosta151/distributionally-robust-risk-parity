"""Scenario-based parameter estimation under a discrete probability distribution.

Implements Eqs. (5)-(6) of Costa & Kwon (2022): given T return scenarios and a
probability vector p on the simplex, the weighted mean and covariance are

    mu(p)    = sum_t p_t xi_t
    Sigma(p) = sum_t p_t (xi_t - mu(p)) (xi_t - mu(p))'

With p uniform these are the sample mean and the (biased, 1/T) sample covariance.
The 1/T scaling has no effect on risk parity portfolios (Corollary 2.4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from drrp.utils.validation import check_finite

ProbabilityLike = np.ndarray | pd.Series | None

_PROB_SUM_TOL = 1e-8
_PROB_NEG_TOL = 1e-12


def uniform_probabilities(n_scenarios: int) -> np.ndarray:
    """Return the discrete uniform distribution q = (1/T, ..., 1/T).

    Args:
        n_scenarios: Number of scenarios T (must be >= 1).

    Returns:
        Array of length T with all entries equal to 1/T.

    Raises:
        ValueError: If n_scenarios < 1.
    """
    if n_scenarios < 1:
        raise ValueError(f"n_scenarios must be >= 1, got {n_scenarios}.")
    return np.full(n_scenarios, 1.0 / n_scenarios)


def validate_probabilities(
    probs: ProbabilityLike,
    n_scenarios: int,
    index: pd.Index | None = None,
) -> np.ndarray:
    """Validate a probability vector and return it as a numpy array.

    Args:
        probs: Probabilities per scenario, or None for the uniform distribution. A
            Series must be indexed exactly like the scenarios (if index is given).
        n_scenarios: Expected number of scenarios T.
        index: Scenario labels used to align a Series input.

    Returns:
        Array of length T on the probability simplex (tiny negatives clipped to 0).

    Raises:
        ValueError: If the shape is wrong, entries are non-finite or negative, or the
            entries do not sum to one.
    """
    if probs is None:
        return uniform_probabilities(n_scenarios)
    if isinstance(probs, pd.Series) and index is not None:
        if not probs.index.equals(index):
            raise ValueError("Probability Series index does not match the scenario index.")
    p = np.asarray(probs, dtype=float).ravel()
    if p.shape != (n_scenarios,):
        raise ValueError(f"Expected {n_scenarios} probabilities, got shape {p.shape}.")
    check_finite("probabilities", p)
    if (p < -_PROB_NEG_TOL).any():
        raise ValueError(f"Probabilities must be non-negative (min = {p.min():.3e}).")
    if abs(p.sum() - 1.0) > _PROB_SUM_TOL:
        raise ValueError(f"Probabilities must sum to one (sum = {p.sum():.12f}).")
    return np.clip(p, 0.0, None)


def _scenario_matrix(returns: pd.DataFrame) -> np.ndarray:
    """Validate a scenario DataFrame and return its values as a float array."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError(f"returns must be a pandas DataFrame, got {type(returns).__name__}.")
    if returns.empty:
        raise ValueError("returns is empty.")
    values = returns.to_numpy(dtype=float)
    check_finite("returns", values)
    return values


def weighted_mean(returns: pd.DataFrame, probs: ProbabilityLike = None) -> pd.Series:
    """Probability-weighted mean of return scenarios (Eq. 5).

    Args:
        returns: Scenario matrix (T x n), index = scenarios, columns = assets.
        probs: Scenario probabilities; None means uniform.

    Returns:
        Series of length n indexed by asset.
    """
    values = _scenario_matrix(returns)
    p = validate_probabilities(probs, values.shape[0], returns.index)
    return pd.Series(p @ values, index=returns.columns)


def centered_scenario_factor(returns: pd.DataFrame, probs: ProbabilityLike = None) -> pd.DataFrame:
    """Return F with rows sqrt(p_t) (xi_t - mu(p)), so that F'F = Sigma(p).

    The factor is an exact square-root representation of the weighted covariance,
    convenient for conic models (sum_squares(F @ y) = y' Sigma(p) y).

    Args:
        returns: Scenario matrix (T x n).
        probs: Scenario probabilities; None means uniform.

    Returns:
        DataFrame (T x n) with the same index and columns as returns.
    """
    values = _scenario_matrix(returns)
    p = validate_probabilities(probs, values.shape[0], returns.index)
    mu = p @ values
    factor = np.sqrt(p)[:, None] * (values - mu)
    return pd.DataFrame(factor, index=returns.index, columns=returns.columns)


def weighted_covariance(returns: pd.DataFrame, probs: ProbabilityLike = None) -> pd.DataFrame:
    """Probability-weighted covariance of return scenarios (Eq. 6).

    Args:
        returns: Scenario matrix (T x n).
        probs: Scenario probabilities; None means uniform (biased sample covariance).

    Returns:
        Symmetric PSD DataFrame (n x n) indexed by asset on both axes.
    """
    factor = centered_scenario_factor(returns, probs).to_numpy()
    cov = factor.T @ factor
    cov = 0.5 * (cov + cov.T)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)
