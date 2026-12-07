"""Tests for the ported SCP-PGA and PGDA algorithms."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from drrp.algorithms.common import (
    GLLMemory,
    barzilai_borwein,
    grad_p,
    objective_p_form,
    scenario_moments,
)
from drrp.algorithms.pgda import PGDA, PGDASettings
from drrp.algorithms.scp_pga import SCPPGA, SCPPGASettings
from drrp.ambiguity.divergences import DIVERGENCES
from drrp.core.estimation import weighted_covariance
from drrp.data.synthetic import paper_factor_returns
from drrp.optimizers.base import AllocationProblem, OptimizationError
from drrp.optimizers.risk_parity import NominalRiskParity


@pytest.fixture(scope="module")
def scenarios() -> pd.DataFrame:
    return paper_factor_returns(n_assets=12, n_scenarios=80, seed=7)


def test_objective_forms_and_gradient(scenarios: pd.DataFrame, rng: np.random.Generator) -> None:
    R = scenarios.to_numpy()
    p = rng.dirichlet(np.ones(R.shape[0]))
    y = rng.uniform(1, 5, R.shape[1])
    _, sigma = scenario_moments(R, p)
    np.testing.assert_allclose(sigma, weighted_covariance(scenarios, p).to_numpy(), rtol=1e-10)
    pi = R @ y
    assert objective_p_form(p, y, pi, 1.0) == pytest.approx(0.5 * y @ sigma @ y - np.log(y).sum())
    # Gradient check by finite differences along a direction in the simplex tangent space.
    d = rng.standard_normal(R.shape[0])
    d -= d.mean()
    eps = 1e-6
    fd = (objective_p_form(p + eps * d, y, pi, 1.0) - objective_p_form(p - eps * d, y, pi, 1.0)) / (
        2 * eps
    )
    assert grad_p(pi, p) @ d == pytest.approx(fd, rel=1e-6)


def test_gll_memory_and_bb() -> None:
    mem = GLLMemory(3)
    assert mem.min() == -np.inf
    for v in (1.0, 2.0, 3.0, 4.0):
        mem.push(v)
    assert mem.values.tolist() == [4.0, 3.0, 2.0] and mem.min() == 2.0
    assert barzilai_borwein(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == pytest.approx(0.5)
    with pytest.raises(OptimizationError):
        barzilai_borwein(np.array([1.0, 0.0]), np.array([0.0, 1.0]))


def test_presets() -> None:
    assert SCPPGASettings.julia().gamma0 == 0.01 and SCPPGASettings.julia().tol == 5e-4
    assert SCPPGASettings.paper().gamma0 == 0.1 and SCPPGASettings.paper().beta == 1e-6
    assert PGDASettings.julia().y_floor == 0.05 and PGDASettings.julia().memory == 20
    with pytest.raises(ValueError):
        SCPPGASettings.from_preset("fast")


@pytest.mark.parametrize("key", sorted(DIVERGENCES))
def test_scp_pga_reaches_saddle_point(key: str, scenarios: pd.DataFrame) -> None:
    opt = SCPPGA(key, 0.3, compute_gap=True)
    sol = opt.solve(AllocationProblem(scenarios))
    info = sol.info
    assert info["converged"]
    amb = opt.ambiguity_set(len(scenarios))
    assert amb.contains(info["p"], tol=1e-6)
    assert info["divergence_value"] == pytest.approx(amb.radius, rel=1e-4)  # active constraint
    assert info["erc_cv_worst_case"] < 1e-8
    assert info["worst_case_variance"] > info["nominal_variance"]
    assert info["saddle_gap_rel"] < 1e-4


@pytest.mark.parametrize("key", ["KL", "H", "TV"])
def test_pgda_agrees_with_scp_pga(key: str, scenarios: pd.DataFrame) -> None:
    problem = AllocationProblem(scenarios)
    x_scp = SCPPGA(key, 0.3).solve(problem).weights
    sol = PGDA(key, 0.3, compute_gap=True).solve(problem)
    assert sol.info["converged"]
    assert sol.info["saddle_gap_rel"] < 1e-4
    assert np.linalg.norm(sol.weights - x_scp) < 1e-3


def test_paper_preset_matches_julia_preset(scenarios: pd.DataFrame) -> None:
    problem = AllocationProblem(scenarios)
    a = SCPPGA("JS", 0.3, preset="julia").solve(problem).weights
    b = SCPPGA("JS", 0.3, preset="paper").solve(problem).weights
    assert np.linalg.norm(a - b) < 1e-3


@pytest.mark.parametrize("cls", [SCPPGA, PGDA])
def test_zero_omega_is_nominal_risk_parity(cls, scenarios: pd.DataFrame) -> None:
    problem = AllocationProblem(scenarios)
    sol = cls("H", 0.0).solve(problem)
    nominal = NominalRiskParity().solve(problem).weights
    np.testing.assert_allclose(sol.weights.to_numpy(), nominal.to_numpy(), atol=1e-10)
    assert sol.info["iterations"] == 0


def test_optimizer_is_picklable_after_solve(scenarios: pd.DataFrame) -> None:
    opt = SCPPGA("TV", 0.2)
    opt.solve(AllocationProblem(scenarios))
    clone = pickle.loads(pickle.dumps(opt))
    assert clone.describe()["params"]["divergence"] == "TV"


def test_describe_and_names() -> None:
    opt = PGDA("hellinger", 0.45)
    assert opt.name == "PGDA_H_0.45"
    desc = opt.describe()
    assert (
        desc["class"] == "PGDA" and desc["params"]["omega"] == 0.45 and desc["params"]["y0"] == 7.0
    )
