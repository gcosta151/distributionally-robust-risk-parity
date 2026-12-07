"""Tests for probability-weighted estimation and risk decompositions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drrp.core.estimation import (
    centered_scenario_factor,
    validate_probabilities,
    weighted_covariance,
    weighted_mean,
)
from drrp.core.risk import portfolio_variance, risk_contribution_cv, risk_contributions


def test_uniform_covariance_is_biased_sample_covariance(scenarios: pd.DataFrame) -> None:
    cov = weighted_covariance(scenarios)
    expected = np.cov(scenarios.to_numpy(), rowvar=False, bias=True)
    np.testing.assert_allclose(cov.to_numpy(), expected, rtol=1e-12, atol=1e-16)
    assert list(cov.index) == list(scenarios.columns)


def test_weighted_moments_match_definition(
    scenarios: pd.DataFrame, rng: np.random.Generator
) -> None:
    p = rng.dirichlet(np.ones(len(scenarios)))
    x = scenarios.to_numpy()
    mu = p @ x
    sigma = sum(p[t] * np.outer(x[t] - mu, x[t] - mu) for t in range(len(p)))
    np.testing.assert_allclose(weighted_mean(scenarios, p).to_numpy(), mu, rtol=1e-12)
    np.testing.assert_allclose(weighted_covariance(scenarios, p).to_numpy(), sigma, rtol=1e-10)
    factor = centered_scenario_factor(scenarios, p).to_numpy()
    np.testing.assert_allclose(factor.T @ factor, sigma, rtol=1e-10)


def test_portfolio_variance_two_forms_agree(
    scenarios: pd.DataFrame, rng: np.random.Generator
) -> None:
    """Eq. (8a) x'Sigma(p)x equals Eq. (8b) p'pi^2 - (p'pi)^2."""
    p = rng.dirichlet(np.ones(len(scenarios)))
    x = pd.Series(rng.dirichlet(np.ones(scenarios.shape[1])), index=scenarios.columns)
    pi = scenarios.to_numpy() @ x.to_numpy()
    var_b = p @ pi**2 - (p @ pi) ** 2
    assert portfolio_variance(x, weighted_covariance(scenarios, p)) == pytest.approx(
        var_b, rel=1e-10
    )


@pytest.mark.parametrize(
    "probs",
    [np.array([0.5, 0.6]), np.array([-0.1, 1.1]), np.array([np.nan, 1.0]), np.array([1.0])],
)
def test_invalid_probabilities_raise(probs: np.ndarray) -> None:
    with pytest.raises(ValueError):
        validate_probabilities(probs, 2)


def test_risk_contributions_sum_to_variance(scenarios: pd.DataFrame) -> None:
    cov = weighted_covariance(scenarios)
    x = pd.Series(0.2, index=scenarios.columns)
    rc = risk_contributions(x, cov)
    assert rc.sum() == pytest.approx(portfolio_variance(x, cov))


def test_cv_is_zero_for_equal_contributions() -> None:
    cov = pd.DataFrame(np.diag([4.0, 1.0]), index=["A", "B"], columns=["A", "B"])
    x = pd.Series([1 / 3, 2 / 3], index=["A", "B"])  # x_i proportional to 1/sigma_i
    assert risk_contribution_cv(x, cov) == pytest.approx(0.0, abs=1e-14)


def test_misaligned_labels_raise() -> None:
    cov = pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="index mismatch"):
        risk_contributions(pd.Series([0.5, 0.5], index=["A", "C"]), cov)
