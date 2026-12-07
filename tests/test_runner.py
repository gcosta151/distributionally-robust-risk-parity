"""Tests for the study runner (specs, naming, caching, reports)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from drrp.data.loader import MarketData
from drrp.optimizers.base import FunctionOptimizer
from drrp.runner import (
    BacktestSpec,
    CacheMismatchError,
    DataSpec,
    ModelSpec,
    StudyMismatchError,
    register_method,
    run_study,
)


@pytest.fixture
def market(weekly_panel) -> MarketData:
    returns, rf = weekly_panel
    return MarketData(returns, rf, "weekly", metadata={"sources": {"synthetic": "v1"}})


@pytest.fixture
def study_kwargs(market, tmp_path) -> dict:
    return {
        "study": "unit",
        "backtest": BacktestSpec(start="2000-01-01"),
        "data": DataSpec(),
        "root": tmp_path,
        "market_data": market,
    }


# ------------------------------------------------------------------ specs and naming
def test_names_and_aliases() -> None:
    assert ModelSpec("nominal_rp").model_id == "nominal_rp/nominal"
    assert ModelSpec("rp").model_id == "nominal_rp/nominal"
    assert ModelSpec("dual", divergence="js", omega=0.3).model_id == "dual/JS_w0.30"
    assert ModelSpec("scp", divergence="H", omega=0.3).model_id == "scp_pga/H_w0.30_julia"
    assert (
        ModelSpec("scp_pga", divergence="H", omega=0.3, params={"preset": "paper"}).model_id
        == "scp_pga/H_w0.30_paper"
    )
    assert (
        ModelSpec("dual", divergence="TV", omega=0.125, params={"polish": False}).model_id
        == "dual/TV_w0.125_polish-False"
    )
    assert ModelSpec("dual", divergence="KL", omega=0.3, name="my_run").model_id == "dual/my_run"


def test_dict_specs_and_defaults_hash_equal() -> None:
    a = ModelSpec.from_any({"method": "scp_pga", "divergence": "JS", "omega": 0.3})
    b = ModelSpec("scp_pga", divergence="JS", omega=0.3, params={"preset": "julia"})
    assert a.to_dict() == b.to_dict() and a.model_id == b.model_id
    with pytest.raises(TypeError):
        ModelSpec.from_any({"method": "dual", "divergnce": "JS"})


@pytest.mark.parametrize(
    "spec, error",
    [
        (ModelSpec("dual", divergence="JS"), ValueError),
        (ModelSpec("nominal_rp", divergence="JS", omega=0.3), ValueError),
        (ModelSpec("dual", divergence="JS", omega=1.5), ValueError),
        (ModelSpec("dual", divergence="Wasserstein", omega=0.3), KeyError),
        (ModelSpec("nope"), KeyError),
        (ModelSpec("dual", divergence="JS", omega=0.3, params={"bogus": 1}), TypeError),
        (ModelSpec("dual", divergence="JS", omega=0.3, name="bad/name"), ValueError),
    ],
)
def test_invalid_specs(spec, error) -> None:
    with pytest.raises(error):
        spec.validate()


def test_auto_study_name() -> None:
    assert f"{DataSpec().label()}_{BacktestSpec().label()}" == "ff30vw_weekly_lb104_2000-latest"
    assert BacktestSpec(end="2016-12-31", transaction_cost_bps=5).label() == "lb104_2000-2016_tc5"


# ------------------------------------------------------------------------- caching
def test_compute_then_load_from_cache(study_kwargs) -> None:
    models = [ModelSpec("nominal_rp"), {"method": "equal_weight"}]
    first = run_study(models=models, **study_kwargs)
    assert first.status == {
        "nominal_rp/nominal": "computed",
        "equal_weight/equal_weight": "computed",
    }
    root = study_kwargs["root"] / "unit"
    assert (root / "study.json").is_file()
    assert (root / "nominal_rp" / "nominal" / "manifest.json").is_file()
    manifest = json.loads((root / "nominal_rp" / "nominal" / "manifest.json").read_text())
    assert (
        manifest["run"]["model_id"] == "nominal_rp/nominal"
        and len(manifest["run"]["spec_hash"]) == 12
    )
    second = run_study(models=models, **study_kwargs)
    assert set(second.status.values()) == {"loaded"}
    pd.testing.assert_series_equal(
        first.analytics["nominal_rp/nominal"].summary,
        second.analytics["nominal_rp/nominal"].summary,
    )
    assert (
        second.report_dir is not None
        and (second.report_dir / "tables" / "summary_full.csv").is_file()
    )


def test_changed_settings_raise_then_rerun_overwrites(study_kwargs) -> None:
    run_study(
        models=[ModelSpec("dual", divergence="H", omega=0.3, name="h")],
        analytics=False,
        **study_kwargs,
    )
    changed = ModelSpec("dual", divergence="H", omega=0.45, name="h")
    with pytest.raises(CacheMismatchError, match="omega: 0.3 -> 0.45"):
        run_study(models=[changed], analytics=False, **study_kwargs)
    dry = run_study(models=[changed], analytics=False, dry_run=True, **study_kwargs)
    assert dry.status["dual/h"].startswith("MISMATCH")
    redo = run_study(models=[changed], analytics=False, rerun=["dual/h"], **study_kwargs)
    assert redo.status["dual/h"] == "recomputed"
    again = run_study(models=[changed], analytics=False, **study_kwargs)
    assert again.status["dual/h"] == "loaded"
    assert again.analytics["dual/h"].metadata["optimizer"]["params"]["omega"] == 0.45


def test_data_change_invalidates_cache(study_kwargs, market) -> None:
    run_study(models=[ModelSpec("equal_weight")], analytics=False, **study_kwargs)
    new_vintage = MarketData(
        market.returns, market.risk_free, "weekly", metadata={"sources": {"synthetic": "v2"}}
    )
    with pytest.raises(CacheMismatchError, match="data_sources"):
        run_study(
            models=[ModelSpec("equal_weight")],
            analytics=False,
            **{**study_kwargs, "market_data": new_vintage},
        )


def test_study_spec_mismatch(study_kwargs) -> None:
    run_study(models=[ModelSpec("equal_weight")], analytics=False, **study_kwargs)
    with pytest.raises(StudyMismatchError, match="lookback"):
        run_study(
            models=[ModelSpec("equal_weight")],
            analytics=False,
            **{**study_kwargs, "backtest": BacktestSpec(start="2000-01-01", lookback=52)},
        )


def test_incomplete_save_requires_rerun(study_kwargs) -> None:
    folder = study_kwargs["root"] / "unit" / "equal_weight" / "equal_weight"
    folder.mkdir(parents=True)
    (folder / "timeseries.parquet").write_bytes(b"partial")
    with pytest.raises(CacheMismatchError, match="incomplete"):
        run_study(models=[ModelSpec("equal_weight")], analytics=False, **study_kwargs)
    out = run_study(models=[ModelSpec("equal_weight")], analytics=False, rerun=True, **study_kwargs)
    assert out.status["equal_weight/equal_weight"] == "recomputed"


def test_dry_run_creates_nothing(study_kwargs) -> None:
    out = run_study(models=[ModelSpec("equal_weight")], dry_run=True, **study_kwargs)
    assert out.status["equal_weight/equal_weight"] == "would compute"
    assert not (study_kwargs["root"] / "unit").exists()


def test_duplicates_and_unknown_rerun_ids(study_kwargs) -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        run_study(models=[ModelSpec("ew"), ModelSpec("equal_weight")], **study_kwargs)
    with pytest.raises(ValueError, match="unknown model ids"):
        run_study(models=[ModelSpec("ew")], rerun=["dual/x"], **study_kwargs)


# ------------------------------------------------------------------- report and custom
def test_report_contents_with_robust_models(study_kwargs) -> None:
    models = [
        ModelSpec("nominal_rp"),
        ModelSpec("dual", divergence="H", omega=0.15),
        ModelSpec("dual", divergence="H", omega=0.3),
    ]
    out = run_study(models=models, **study_kwargs)
    figures = {p.name for p in (out.report_dir / "figures").glob("*.png")}
    assert {
        "wealth.png",
        "relative_wealth.png",
        "relative_wealth_grid_full.png",
        "sharpe_full.png",
    } <= figures
    diff = pd.read_csv(out.report_dir / "tables" / "difference_vs_benchmark_full.csv", index_col=0)
    assert list(diff.columns) == ["dual/H_w0.15", "dual/H_w0.30"]


def test_custom_registered_method(study_kwargs) -> None:
    def make_tilted(name: str, tilt: float = 0.5) -> FunctionOptimizer:
        def weights(problem):
            w = np.full(problem.n_assets, 1.0 / problem.n_assets)
            w[0] += tilt * w[1]
            w[1] -= tilt * w[1]
            return pd.Series(w, index=problem.assets)

        opt = FunctionOptimizer(name, weights)
        opt.params = {"tilt": tilt}
        return opt

    register_method("tilted_ew", make_tilted, overwrite=True)
    spec = ModelSpec("tilted_ew", params={"tilt": 0.25})
    assert spec.model_id == "tilted_ew/tilted_ew_tilt-0.25"
    out = run_study(models=[spec], analytics=False, **study_kwargs)
    assert out.status[spec.model_id] == "computed"
