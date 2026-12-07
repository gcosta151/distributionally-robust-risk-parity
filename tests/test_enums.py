"""DivergenceType and Preset: string enums accepted alongside plain strings."""

from __future__ import annotations

import json

import numpy as np
import pytest

from drrp import DivergenceType, Preset
from drrp.algorithms.dual import DualDRRP
from drrp.algorithms.pgda import PGDA, PGDASettings
from drrp.algorithms.scp_pga import SCPPGA, SCPPGASettings
from drrp.ambiguity.divergences import DIVERGENCES, get_divergence
from drrp.ambiguity.sets import AmbiguitySet
from drrp.data.synthetic import paper_factor_returns
from drrp.optimizers.base import AllocationProblem
from drrp.runner import ModelSpec


def test_members_cover_every_divergence() -> None:
    assert {m.value for m in DivergenceType} == set(DIVERGENCES)


@pytest.mark.parametrize("member", list(DivergenceType))
def test_member_equals_its_string_value(member: DivergenceType) -> None:
    assert member == member.value
    assert f"{member}" == member.value and str(member) == member.value
    assert json.dumps(member) == json.dumps(member.value)
    assert get_divergence(member).key == member.value


def test_unknown_divergence_lists_the_enum() -> None:
    with pytest.raises(KeyError, match="DivergenceType.HELLINGER"):
        get_divergence("Helinger")


def test_presets_resolve_from_enum_and_string() -> None:
    assert SCPPGASettings.from_preset(Preset.PAPER) == SCPPGASettings.from_preset("paper")
    assert PGDASettings.from_preset(Preset.JULIA) == PGDASettings.from_preset("JULIA")
    assert SCPPGA("H", 0.3, preset=Preset.PAPER).preset == "paper"
    with pytest.raises(ValueError, match="Preset.JULIA"):
        PGDA("H", 0.3, preset="jula")


def test_enum_and_string_give_the_same_portfolio() -> None:
    problem = AllocationProblem(paper_factor_returns(n_assets=6, n_scenarios=50, seed=7))
    a = DualDRRP(DivergenceType.HELLINGER, 0.3).solve(problem)
    b = DualDRRP("H", 0.3).solve(problem)
    np.testing.assert_allclose(a.weights.to_numpy(), b.weights.to_numpy(), atol=1e-12)
    assert DualDRRP(DivergenceType.HELLINGER, 0.3).name == DualDRRP("H", 0.3).name
    assert (
        AmbiguitySet(DivergenceType.TOTAL_VARIATION, 0.3, 50).radius
        == AmbiguitySet("TV", 0.3, 50).radius
    )


def test_model_specs_with_enums_match_string_specs() -> None:
    """Cached study results stay valid: same model id and same canonical description."""
    pairs = [
        (
            ModelSpec("dual", divergence=DivergenceType.JENSEN_SHANNON, omega=0.3),
            ModelSpec("dual", divergence="JS", omega=0.3),
        ),
        (
            ModelSpec(
                "scp_pga",
                divergence=DivergenceType.HELLINGER,
                omega=0.3,
                params={"preset": Preset.PAPER},
            ),
            ModelSpec("scp_pga", divergence="H", omega=0.3, params={"preset": "paper"}),
        ),
        (
            ModelSpec(
                "pgda",
                divergence=DivergenceType.TOTAL_VARIATION,
                omega=0.15,
                params={"preset": Preset.JULIA},
            ),
            ModelSpec("pgda", divergence="TV", omega=0.15),
        ),
    ]
    for enum_spec, str_spec in pairs:
        enum_spec.validate()
        assert enum_spec.model_id == str_spec.model_id
        assert json.dumps(enum_spec.to_dict(), sort_keys=True) == json.dumps(
            str_spec.to_dict(), sort_keys=True
        )
