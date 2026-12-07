"""Tests for divergences and ambiguity sets."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from drrp.ambiguity.divergences import DIVERGENCES, extreme_distribution, get_divergence
from drrp.ambiguity.sets import AmbiguitySet


def _julia_value(key: str, p: np.ndarray, q: np.ndarray) -> float:
    """Divergence formulas exactly as written in OptMod2.jl (distLim / Pi_U)."""
    if key == "KL":
        return float(np.sum(p * np.log(p / q)))
    if key == "SKL":
        return 0.5 * float(np.sum((p - q) * np.log(p / q)))
    if key == "JS":
        return 0.5 * float(np.sum(p * np.log(p) + q * np.log(q) - (p + q) * np.log(0.5 * (p + q))))
    if key == "H":
        return 0.5 * float(np.sum(p - 2 * np.sqrt(p) * np.sqrt(q) + q))
    return 0.5 * float(np.sum(np.abs(p - q)))


@pytest.mark.parametrize("key", sorted(DIVERGENCES))
def test_values_match_julia_formulas(key: str, rng: np.random.Generator) -> None:
    p = rng.dirichlet(np.ones(20))
    q = np.full(20, 1 / 20)
    assert get_divergence(key).value(p, q) == pytest.approx(_julia_value(key, p, q), rel=1e-12)
    assert get_divergence(key).value(q, q) == pytest.approx(0.0, abs=1e-15)


def test_upper_bounds_match_paper_example() -> None:
    """Sec. 3.1 example with T = 10: B_JS ~ 0.5256, B_H ~ 0.6838, B_TV = 0.9."""
    assert get_divergence("JS").upper_bound(10) == pytest.approx(0.5256, abs=1e-4)
    assert get_divergence("H").upper_bound(10) == pytest.approx(0.6838, abs=1e-4)
    assert get_divergence("TV").upper_bound(10) == pytest.approx(0.9, abs=1e-12)
    assert get_divergence("KL").upper_bound(10) == pytest.approx(np.log(10), abs=1e-12)


def test_radius_powers_follow_distlim() -> None:
    for key in ("KL", "SKL", "JS", "H"):
        amb = AmbiguitySet(key, 0.3, 50)
        assert amb.radius == pytest.approx(0.09 * amb.upper_bound)
    tv = AmbiguitySet("TV", 0.3, 50)
    assert tv.radius == pytest.approx(0.3 * tv.upper_bound)


def test_extreme_distribution_sums_to_one() -> None:
    s = extreme_distribution(7)
    assert s.sum() == pytest.approx(1.0) and s[0] == 1e-20


def test_aliases_and_unknown() -> None:
    assert get_divergence("hellinger").key == "H"
    assert get_divergence("Jensen-Shannon").key == "JS"
    with pytest.raises(KeyError):
        get_divergence("wasserstein")


@pytest.mark.parametrize("key", sorted(DIVERGENCES))
def test_projection_is_optimal_and_feasible(key: str, rng: np.random.Generator) -> None:
    T = 40
    amb = AmbiguitySet(key, 0.3, T)
    u = amb.nominal + rng.standard_normal(T) * 0.05
    p = amb.project(u)
    assert amb.contains(p, tol=1e-6)
    # Variational inequality (u - p)'(z - p) <= 0 for feasible z.
    for z in (amb.nominal, amb.project(amb.nominal + rng.standard_normal(T) * 0.1)):
        assert float((u - p) @ (z - p)) <= 1e-6
    # A point already inside the set projects onto itself.
    inside = 0.5 * (amb.nominal + p)
    np.testing.assert_allclose(amb.project(inside), inside, atol=1e-6)


def test_projection_handles_far_points() -> None:
    """Large ascent steps produce points far from the simplex (regression test)."""
    T = 104
    amb = AmbiguitySet("SKL", 0.3, T)
    u = np.linspace(0.01, 4.26, T)
    p = amb.project(u)
    assert amb.contains(p, tol=1e-6)


def test_zero_radius_returns_nominal() -> None:
    amb = AmbiguitySet("JS", 0.0, 10)
    np.testing.assert_allclose(amb.project(np.arange(10.0)), amb.nominal)


def test_invalid_inputs_and_pickle() -> None:
    with pytest.raises(ValueError):
        AmbiguitySet("JS", 1.5, 10)
    amb = AmbiguitySet("H", 0.2, 10)
    amb.project(amb.nominal + 0.01 * np.arange(10) - 0.045)
    clone = pickle.loads(pickle.dumps(amb))
    assert clone.radius == amb.radius and clone._problem is None
