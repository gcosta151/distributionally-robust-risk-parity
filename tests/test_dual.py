"""Tests for the dualized min-min DRRP optimizer."""

from __future__ import annotations

import pickle

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from drrp.algorithms.diagnostics import worst_case_distribution
from drrp.algorithms.dual import DualDRRP, build_dual_problem
from drrp.algorithms.scp_pga import SCPPGA
from drrp.ambiguity.divergences import DIVERGENCES
from drrp.data.synthetic import paper_factor_returns
from drrp.optimizers.base import AllocationProblem
from drrp.optimizers.risk_parity import NominalRiskParity


@pytest.fixture(scope="module")
def scenarios() -> pd.DataFrame:
    return paper_factor_returns(n_assets=12, n_scenarios=80, seed=11)


@pytest.mark.parametrize("key", sorted(DIVERGENCES))
def test_dual_matches_scp_pga_and_is_a_saddle_point(key: str, scenarios: pd.DataFrame) -> None:
    problem = AllocationProblem(scenarios)
    sol = DualDRRP(key, 0.3, compute_gap=True).solve(problem)
    info = sol.info
    assert sol.status == "optimal"
    assert info["polish_accepted"]
    assert info["erc_cv_worst_case"] < 1e-10
    assert info["saddle_gap_rel"] < 1e-6
    assert info["divergence_value"] == pytest.approx(info["radius"], rel=1e-4)
    assert info["dual_mass"] == pytest.approx(1.0, abs=1e-4)
    assert info["worst_case_variance"] > info["nominal_variance"]
    x_scp = SCPPGA(key, 0.3).solve(problem).weights
    assert np.linalg.norm(sol.weights - x_scp) < 1e-3


@pytest.mark.parametrize("key", ["H", "KL"])
def test_dual_recovered_distribution_is_the_worst_case(key: str, scenarios: pd.DataFrame) -> None:
    opt = DualDRRP(key, 0.3, polish=False)
    sol = opt.solve(AllocationProblem(scenarios))
    pi = scenarios.to_numpy() @ sol.weights.to_numpy()
    p_wc, _ = worst_case_distribution(pi, opt.ambiguity_set(len(scenarios)))
    assert np.abs(sol.info["p"] - p_wc).sum() < 1e-3


def test_without_polish_conic_accuracy(scenarios: pd.DataFrame) -> None:
    problem = AllocationProblem(scenarios)
    raw = DualDRRP("JS", 0.3, polish=False).solve(problem)
    polished = DualDRRP("JS", 0.3).solve(problem)
    assert raw.info["erc_cv_worst_case"] < 1e-3
    assert not raw.info["polish_accepted"]
    assert np.abs(raw.weights - polished.weights).max() < 1e-3


def test_polish_guard_rejects_large_moves(scenarios: pd.DataFrame) -> None:
    sol = DualDRRP("TV", 0.3, polish_tol=0.0).solve(AllocationProblem(scenarios))
    assert not sol.info["polish_accepted"] or sol.info["polish_weight_change"] == 0.0


def test_zero_omega_is_nominal(scenarios: pd.DataFrame) -> None:
    problem = AllocationProblem(scenarios)
    sol = DualDRRP("H", 0.0).solve(problem)
    nominal = NominalRiskParity().solve(problem).weights
    np.testing.assert_allclose(sol.weights.to_numpy(), nominal.to_numpy(), atol=1e-12)


def test_alternative_solver_attempts(scenarios: pd.DataFrame) -> None:
    problem = AllocationProblem(scenarios)
    scs = DualDRRP(
        "H", 0.3, solver_attempts=((cp.SCS, {"eps": 1e-9, "max_iters": 200_000}),)
    ).solve(problem)
    assert scs.info["solver"] == cp.SCS and scs.info["solver_attempt"] == 0
    ref = DualDRRP("H", 0.3).solve(problem)
    assert np.abs(scs.weights - ref.weights).max() < 1e-4


def test_fallback_to_next_attempt(scenarios: pd.DataFrame) -> None:
    attempts = ((cp.CLARABEL, {"max_iter": 1}), (cp.CLARABEL, {}))
    sol = DualDRRP("TV", 0.3, solver_attempts=attempts).solve(AllocationProblem(scenarios))
    assert sol.info["solver_attempt"] == 1


def test_diagnostics_flag(scenarios: pd.DataFrame) -> None:
    sol = DualDRRP("KL", 0.3, diagnostics=False).solve(AllocationProblem(scenarios))
    assert np.isnan(sol.info["nominal_variance"])


def test_scale_invariance(scenarios: pd.DataFrame) -> None:
    a = DualDRRP("H", 0.3).solve(AllocationProblem(scenarios)).weights
    b = DualDRRP("H", 0.3).solve(AllocationProblem(scenarios * 10.0)).weights
    # Rescaling changes the data only in the last bits; differences are solver noise.
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-5)


def test_builder_shapes_and_pickle(scenarios: pd.DataFrame) -> None:
    model = build_dual_problem("TV", scenarios.to_numpy(), 0.2, 1.0)
    assert model.y.shape == (scenarios.shape[1],)
    opt = DualDRRP("SKL", 0.15)
    opt.solve(AllocationProblem(scenarios))
    clone = pickle.loads(pickle.dumps(opt))
    assert clone.describe()["params"]["algorithm"] == "Dual"
    assert clone.name == "Dual_SKL_0.15"
    with pytest.raises(ValueError):
        DualDRRP("H", 0.3, solver_attempts=())
