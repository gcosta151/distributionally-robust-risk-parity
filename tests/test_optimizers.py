"""Tests for the optimizer interface, heuristics and nominal risk parity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drrp.core.estimation import weighted_covariance
from drrp.core.risk import risk_contribution_cv
from drrp.optimizers.base import AllocationProblem, FunctionOptimizer, OptimizationError
from drrp.optimizers.heuristics import EqualWeight, InverseVolatility
from drrp.optimizers.risk_parity import NominalRiskParity


def test_equal_weight(scenarios: pd.DataFrame) -> None:
    sol = EqualWeight().solve(AllocationProblem(scenarios))
    assert sol.weights.tolist() == pytest.approx([0.2] * 5)


def test_inverse_volatility(scenarios: pd.DataFrame) -> None:
    sol = InverseVolatility().solve(AllocationProblem(scenarios))
    inv = 1 / scenarios.std(ddof=0)
    np.testing.assert_allclose(sol.weights.to_numpy(), (inv / inv.sum()).to_numpy())


def test_risk_parity_equalizes_risk_contributions(scenarios: pd.DataFrame) -> None:
    sol = NominalRiskParity().solve(AllocationProblem(scenarios))
    cov = weighted_covariance(scenarios)
    assert risk_contribution_cv(sol.weights, cov) < 1e-10
    assert sol.status == "optimal"
    assert sol.info["polish_iterations"] <= 5


def test_risk_parity_is_kappa_invariant(scenarios: pd.DataFrame) -> None:
    w1 = NominalRiskParity(kappa=1.0).solve(AllocationProblem(scenarios)).weights
    w2 = NominalRiskParity(kappa=37.0).solve(AllocationProblem(scenarios)).weights
    np.testing.assert_allclose(w1.to_numpy(), w2.to_numpy(), atol=1e-10)


def test_risk_parity_closed_form_for_diagonal_covariance() -> None:
    vols = np.array([0.1, 0.2, 0.4])
    cov = pd.DataFrame(np.diag(vols**2), index=list("ABC"), columns=list("ABC"))
    result = NominalRiskParity().solve_covariance(cov)
    expected = (1 / vols) / (1 / vols).sum()
    np.testing.assert_allclose(result.weights.to_numpy(), expected, atol=1e-12)


def test_risk_parity_two_assets_ignores_correlation() -> None:
    """With two assets, ERC weights are proportional to 1/sigma for any correlation."""
    s1, s2, rho = 0.15, 0.30, 0.6
    cov = pd.DataFrame(
        [[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]], index=["A", "B"], columns=["A", "B"]
    )
    w = NominalRiskParity().solve_covariance(cov).weights
    assert w["A"] == pytest.approx(s2 / (s1 + s2), abs=1e-12)


def test_risk_parity_without_polish_still_meets_relaxed_tolerance(scenarios: pd.DataFrame) -> None:
    sol = NominalRiskParity(polish=False).solve(AllocationProblem(scenarios))
    assert sol.info["erc_cv"] < 1e-4


def test_risk_parity_rejects_bad_covariance() -> None:
    bad = pd.DataFrame([[1.0, 2.0], [2.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="positive semi-definite"):
        NominalRiskParity().solve_covariance(bad)
    asym = pd.DataFrame([[1.0, 0.1], [0.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError, match="symmetric"):
        NominalRiskParity().solve_covariance(asym)


def test_invalid_output_weights_raise(scenarios: pd.DataFrame) -> None:
    short = FunctionOptimizer("short", lambda p: pd.Series([1.5, -0.5, 0, 0, 0], index=p.assets))
    with pytest.raises(OptimizationError, match="negative"):
        short.solve(AllocationProblem(scenarios))
    wrong = FunctionOptimizer("wrong", lambda p: pd.Series(0.25, index=list("ABCX")))
    with pytest.raises(OptimizationError, match="index mismatch"):
        wrong.solve(AllocationProblem(scenarios))


def test_problem_rejects_non_finite(scenarios: pd.DataFrame) -> None:
    bad = scenarios.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        AllocationProblem(bad)
