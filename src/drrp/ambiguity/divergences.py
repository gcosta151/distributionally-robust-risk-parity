"""Statistical distances between discrete distributions (Sec. 3.1, Eqs. 14-17).

Each divergence D(p, q) provides a numeric value, a DCP-compliant CVXPY expression
(convex in p for fixed q), and the exponent used to size the ambiguity radius,
d = omega**power * B(T) (Eqs. 19-21). The five measures match the original Julia
implementation (OptMod2.jl): KL, symmetric KL, Jensen-Shannon, squared Hellinger
(with the 1/2 factor) and total variation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum

import cvxpy as cp
import numpy as np
from scipy.special import rel_entr


class DivergenceType(StrEnum):
    """The statistical distances available for the ambiguity set.

    Members are strings, so ``DivergenceType.HELLINGER == "H"`` and either form can be
    passed wherever a divergence is expected. The values are the keys used in model
    names, saved results and study files.
    """

    KL = "KL"
    """Kullback-Leibler divergence."""
    SYMMETRIC_KL = "SKL"
    """Symmetric Kullback-Leibler divergence, 1/2 sum (p - q) ln(p / q)."""
    JENSEN_SHANNON = "JS"
    """Jensen-Shannon divergence."""
    HELLINGER = "H"
    """Squared Hellinger distance, with the 1/2 factor."""
    TOTAL_VARIATION = "TV"
    """Total variation distance, 1/2 ||p - q||_1."""


# The original code approximates the extreme distribution s = (1, 0, ..., 0) with
# (a, ..., a, 1 - (T - 1) a), a = 1e-20, so that log terms stay finite (distLim).
EXTREME_EPS = 1e-20


def extreme_distribution(n_scenarios: int, eps: float = EXTREME_EPS) -> np.ndarray:
    """Return the near-degenerate distribution used to compute B(T) (Eq. 18).

    Args:
        n_scenarios: Number of scenarios T >= 2.
        eps: Mass assigned to each of the first T - 1 scenarios.

    Returns:
        Array (eps, ..., eps, 1 - (T - 1) eps).
    """
    if n_scenarios < 2:
        raise ValueError(f"n_scenarios must be >= 2, got {n_scenarios}.")
    s = np.full(n_scenarios, eps)
    s[-1] = 1.0 - eps * (n_scenarios - 1)
    return s


class Divergence(ABC):
    """A convex statistical distance D(p, q) between discrete distributions.

    Attributes:
        key: Short identifier (e.g. "JS").
        label: Human-readable name.
        radius_power: Exponent on omega in d = omega**power * B(T).
    """

    key: str = ""
    label: str = ""
    radius_power: int = 2

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    @abstractmethod
    def value(self, p: np.ndarray, q: np.ndarray) -> float:
        """Numeric value of D(p, q)."""

    @abstractmethod
    def cvxpy_expr(self, p: cp.Expression, q: np.ndarray) -> cp.Expression:
        """CVXPY expression of D(p, q), convex in p."""

    def upper_bound(self, n_scenarios: int) -> float:
        """Practical upper bound B(T) = D(s, q) for uniform q (Eq. 18).

        Args:
            n_scenarios: Number of scenarios T.

        Returns:
            B(T).
        """
        q = np.full(n_scenarios, 1.0 / n_scenarios)
        return self.value(extreme_distribution(n_scenarios), q)


class KullbackLeibler(Divergence):
    """KL divergence, D(p, q) = sum_t p_t ln(p_t / q_t) (Eq. 14)."""

    key = "KL"
    label = "Kullback-Leibler"
    radius_power = 2

    def value(self, p: np.ndarray, q: np.ndarray) -> float:
        return float(np.sum(rel_entr(p, q)))

    def cvxpy_expr(self, p: cp.Expression, q: np.ndarray) -> cp.Expression:
        return cp.sum(cp.rel_entr(p, q))


class SymmetricKL(Divergence):
    """Symmetrized KL, D(p, q) = 0.5 sum_t (p_t - q_t) ln(p_t / q_t)."""

    key = "SKL"
    label = "Symmetric KL"
    radius_power = 2

    def value(self, p: np.ndarray, q: np.ndarray) -> float:
        return 0.5 * float(np.sum(rel_entr(p, q)) + np.sum(rel_entr(q, p)))

    def cvxpy_expr(self, p: cp.Expression, q: np.ndarray) -> cp.Expression:
        return 0.5 * (cp.sum(cp.rel_entr(p, q)) + cp.sum(cp.rel_entr(q, p)))


class JensenShannon(Divergence):
    """Jensen-Shannon divergence, 0.5 KL(p, m) + 0.5 KL(q, m), m = (p + q) / 2 (Eq. 15)."""

    key = "JS"
    label = "Jensen-Shannon"
    radius_power = 2

    def value(self, p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        return 0.5 * float(np.sum(rel_entr(p, m)) + np.sum(rel_entr(q, m)))

    def cvxpy_expr(self, p: cp.Expression, q: np.ndarray) -> cp.Expression:
        m = 0.5 * (p + q)
        return 0.5 * (cp.sum(cp.rel_entr(p, m)) + cp.sum(cp.rel_entr(q, m)))


class Hellinger(Divergence):
    """Squared Hellinger distance, 0.5 sum_t (sqrt(p_t) - sqrt(q_t))^2 (Eq. 16)."""

    key = "H"
    label = "Hellinger"
    radius_power = 2

    def value(self, p: np.ndarray, q: np.ndarray) -> float:
        return 0.5 * float(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2))

    def cvxpy_expr(self, p: cp.Expression, q: np.ndarray) -> cp.Expression:
        return 0.5 * cp.sum(p + q) - cp.sum(cp.multiply(np.sqrt(q), cp.sqrt(p)))


class TotalVariation(Divergence):
    """Total variation distance, 0.5 ||p - q||_1 (Eq. 17)."""

    key = "TV"
    label = "Total variation"
    radius_power = 1

    def value(self, p: np.ndarray, q: np.ndarray) -> float:
        return 0.5 * float(np.sum(np.abs(p - q)))

    def cvxpy_expr(self, p: cp.Expression, q: np.ndarray) -> cp.Expression:
        return 0.5 * cp.norm1(p - q)


DIVERGENCES: dict[str, type[Divergence]] = {
    cls.key: cls for cls in (KullbackLeibler, SymmetricKL, JensenShannon, Hellinger, TotalVariation)
}
_ALIASES = {
    "KL": "KL",
    "KULLBACK-LEIBLER": "KL",
    "SKL": "SKL",
    "SYMMETRIC-KL": "SKL",
    "JS": "JS",
    "JENSEN-SHANNON": "JS",
    "H": "H",
    "HELLINGER": "H",
    "TV": "TV",
    "TOTAL-VARIATION": "TV",
}


def get_divergence(divergence: DivergenceType | str | Divergence) -> Divergence:
    """Return a Divergence instance from a key, alias or instance.

    Args:
        divergence: A DivergenceType member, its string value ("KL", "SKL", "JS", "H",
            "TV"; case-insensitive, long names such as "hellinger" allowed) or a
            Divergence instance.

    Returns:
        Divergence instance.

    Raises:
        KeyError: If the name is unknown.
    """
    if isinstance(divergence, Divergence):
        return divergence
    key = _ALIASES.get(str(divergence).strip().upper().replace("_", "-").replace(" ", "-"))
    if key is None:
        choices = ", ".join(f"DivergenceType.{m.name} ({m.value!r})" for m in DivergenceType)
        raise KeyError(f"Unknown divergence {divergence!r}; choose from {choices}.")
    return DIVERGENCES[key]()
