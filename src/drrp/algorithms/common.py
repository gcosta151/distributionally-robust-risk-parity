"""Building blocks shared by the DRRP algorithms (ports of OptMod2.jl helpers).

Notation: R is the T x n scenario matrix, p a probability vector on the scenarios,
y the unnormalized proxy portfolio, pi = R y the proxy portfolio return scenarios and
kappa the log-barrier weight. The DRRP objective (Eq. 22) is

    f(y, p) = 0.5 * (p' pi^2 - (p' pi)^2) - kappa * sum ln y      (Eq. 22b)
            = 0.5 * y' Sigma(p) y - kappa * sum ln y               (Eq. 22a)

The original code formed Omega = pi pi' (T x T) explicitly; here p' Omega p is computed
as (p' pi)^2, which is the same quantity without the O(T^2) memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from drrp.optimizers.base import OptimizationError


class Preset(StrEnum):
    """Parameter presets of the ported algorithms (SCP-PGA and PGDA).

    Members are strings, so ``Preset.JULIA == "julia"`` and either form can be passed.
    """

    JULIA = "julia"
    """Step sizes and tolerances of the original Julia code (the baseline)."""
    PAPER = "paper"
    """Settings reported in Sec. 4.1 of the paper."""


def resolve_preset(preset: Preset | str) -> Preset:
    """Return the Preset for a member or its string value (case-insensitive).

    Raises:
        ValueError: If the preset is unknown.
    """
    try:
        return Preset(str(preset).strip().lower())
    except ValueError:
        choices = ", ".join(f"Preset.{m.name} ({m.value!r})" for m in Preset)
        raise ValueError(f"Unknown preset {preset!r}; choose from {choices}.") from None


def scenario_moments(returns: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and covariance of scenarios (Eqs. 5-6).

    Args:
        returns: Scenario matrix (T x n).
        p: Probabilities (length T).

    Returns:
        Tuple (mu, Sigma).
    """
    mu = p @ returns
    centered = returns - mu
    sigma = (centered * p[:, None]).T @ centered
    return mu, 0.5 * (sigma + sigma.T)


def objective_p_form(p: np.ndarray, y: np.ndarray, pi: np.ndarray, kappa: float) -> float:
    """f(y, p) via Eq. (22b) (the original `f_RP`)."""
    mean = float(p @ pi)
    return 0.5 * (float(p @ pi**2) - mean**2) - kappa * float(np.sum(np.log(y)))


def objective_y_form(sigma: np.ndarray, y: np.ndarray, kappa: float) -> float:
    """f(y, p) via Eq. (22a) for a given Sigma(p) (the original `f_RP2`)."""
    return 0.5 * float(y @ sigma @ y) - kappa * float(np.sum(np.log(y)))


def grad_p(pi: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Gradient of f in p (Eq. 32): 0.5 pi^2 - Omega p, with Omega p = pi (pi' p)."""
    return 0.5 * pi**2 - pi * float(pi @ p)


def grad_y(sigma: np.ndarray, y: np.ndarray, kappa: float) -> np.ndarray:
    """Gradient of f in y (Eq. 31): Sigma y - kappa / y."""
    return sigma @ y - kappa / y


def barzilai_borwein(dx: np.ndarray, dg: np.ndarray) -> float:
    """Spectral step ||dx||^2 / |dx' dg| (Eqs. 35-36), as in the original code.

    Args:
        dx: Change in the iterate.
        dg: Change in the gradient.

    Returns:
        Step size.

    Raises:
        OptimizationError: If the step is undefined (zero or non-finite denominator).
    """
    denom = abs(float(dx @ dg))
    step = float(dx @ dx) / denom if denom > 0 else np.inf
    if not np.isfinite(step):
        raise OptimizationError("Barzilai-Borwein step is undefined (dx' dg = 0).")
    return step


class GLLMemory:
    """Rolling memory of objective values for the GLL non-monotone line search (Eq. 37).

    Mirrors the original implementation exactly: a length-m vector initialized to
    -inf and shifted on every push. Consequently, for the ascent (min over memory) the
    acceptance test is vacuous until the memory is full, while for the descent (max
    over memory) it reduces to Armijo against the current value.

    Args:
        size: Memory length m >= 1.
    """

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(f"GLL memory size must be >= 1, got {size}.")
        self.values = np.full(size, -np.inf)

    def push(self, value: float) -> None:
        """Insert the newest value at the front, dropping the oldest."""
        self.values[1:] = self.values[:-1]
        self.values[0] = value

    def min(self) -> float:
        return float(np.min(self.values))

    def max(self) -> float:
        return float(np.max(self.values))


@dataclass
class DRRPRun:
    """Result of one DRRP solve (one estimation window).

    Args:
        weights: Final DRRP portfolio x* = RP(Sigma(p_final)).
        proxy: Unnormalized proxy y* for the final covariance.
        p: Final adversarial distribution p*.
        sigma: Covariance Sigma(p) used for the final portfolio.
        sigma_nominal: Nominal (uniform) covariance.
        weights_nominal: Nominal risk parity portfolio.
        iterations: Number of iterations performed.
        converged: True if the stopping rule was met before max_iter.
        history: Per-iteration log (objective, step sizes, line-search factor, change).
        info: Additional scalar diagnostics.
    """

    weights: pd.Series
    proxy: pd.Series
    p: np.ndarray
    sigma: pd.DataFrame
    sigma_nominal: pd.DataFrame
    weights_nominal: pd.Series
    iterations: int
    converged: bool
    history: pd.DataFrame
    info: dict[str, Any] = field(default_factory=dict)
