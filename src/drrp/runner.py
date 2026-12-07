"""Study runner: declarative model specs, cached runs and comparison reports.

A *study* fixes the data and the backtest configuration; *models* are run inside it.
Each model is described by a ModelSpec (or a plain dict with the same keys), built
through a method registry, backtested, and its standard analytics are saved under

    <root>/<study>/<model_type>/<model_name>/      (default root: <repo>/results/studies)

Caching: every saved model carries a spec hash in its manifest, computed from the model
spec (method, ambiguity, effective parameters), the backtest spec, the data spec and the
checksums of the raw data files. On a later call the model is loaded from disk if the
hash matches. If the folder exists but the hash differs (same name, different settings),
a CacheMismatchError is raised with the differing fields; pass rerun=True (or the model's
id) to recompute and overwrite it in place. A study folder records its data and backtest
specs in study.json; reusing a study name with different specs raises StudyMismatchError.

Analytics: per-model analytics are always computed and saved (they are the cache). With
analytics=True, run_study also builds a comparison report (tables and figures) for the
selected models under <study>/reports/<report_name>/.

Example:
    >>> from drrp.runner import BacktestSpec, ModelSpec, run_study
    >>> models = [
    ...     ModelSpec("nominal_rp"),
    ...     ModelSpec("dual", divergence="JS", omega=0.30),
    ...     {"method": "scp_pga", "divergence": "H", "omega": 0.30, "params": {"preset": "paper"}},
    ... ]
    >>> result = run_study("ff30_weekly", models, backtest=BacktestSpec(start="2000-01-01"))
    >>> result.comparison.summary_table()
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from drrp.ambiguity.divergences import get_divergence
from drrp.backtest.analytics import PortfolioAnalytics
from drrp.backtest.engine import BacktestConfig, Backtester
from drrp.data.cache import _find_repo_root
from drrp.data.loader import MarketData, load_industry_returns
from drrp.optimizers.base import Optimizer

logger = logging.getLogger(__name__)

PAPER_SUBPERIOD = {"2000-2016": ("2000-01-01", "2016-12-31")}


class CacheMismatchError(RuntimeError):
    """A saved model has the same name but was produced with different settings."""


class StudyMismatchError(RuntimeError):
    """A study folder exists with a different data or backtest specification."""


# ----------------------------------------------------------------------------- registry
@dataclass(frozen=True)
class MethodInfo:
    """Registry entry describing how to build an optimizer from a ModelSpec.

    Args:
        key: Canonical method key (folder name level 1, e.g. "dual").
        factory: Callable returning an Optimizer. Robust methods are called as
            factory(divergence, omega, name=..., **params); others as
            factory(name=..., **params).
        robust: True if the method needs an ambiguity set (divergence and omega).
        base_name: Model folder name for non-robust methods with no extra parameters.
        name_params: Parameters always shown in the model name (with defaults applied).
        defaults: Default parameter values used for naming and hashing, so that leaving a
            parameter out and passing its default produce the same model.
        aliases: Alternative spellings of the key.
    """

    key: str
    factory: Callable[..., Optimizer]
    robust: bool
    base_name: str = ""
    name_params: tuple[str, ...] = ()
    defaults: Mapping[str, Any] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()


_REGISTRY: dict[str, MethodInfo] = {}
_ALIASES: dict[str, str] = {}


def register_method(
    key: str,
    factory: Callable[..., Optimizer],
    robust: bool = False,
    base_name: str | None = None,
    name_params: Sequence[str] = (),
    defaults: Mapping[str, Any] | None = None,
    aliases: Sequence[str] = (),
    overwrite: bool = False,
) -> MethodInfo:
    """Register an allocation method so that ModelSpec(method=key, ...) can build it.

    Args:
        key: Canonical method key (lowercase letters, digits, underscores).
        factory: Optimizer factory (see MethodInfo).
        robust: Whether the method requires divergence and omega.
        base_name: Model name for non-robust specs without parameters (default: key).
        name_params: Parameters always included in the model name.
        defaults: Default parameter values for naming/hashing.
        aliases: Alternative keys.
        overwrite: Allow replacing an existing registration.

    Returns:
        The MethodInfo registered.

    Raises:
        ValueError: If the key is invalid or already registered (and overwrite is False).
    """
    if not re.fullmatch(r"[a-z0-9_]+", key):
        raise ValueError(f"Method key must match [a-z0-9_]+, got {key!r}.")
    if key in _REGISTRY and not overwrite:
        raise ValueError(
            f"Method {key!r} is already registered; pass overwrite=True to replace it."
        )
    info = MethodInfo(
        key=key,
        factory=factory,
        robust=robust,
        base_name=base_name or key,
        name_params=tuple(name_params),
        defaults=dict(defaults or {}),
        aliases=tuple(aliases),
    )
    _REGISTRY[key] = info
    for alias in (key, *aliases):
        _ALIASES[alias.lower()] = key
    return info


def get_method(method: str) -> MethodInfo:
    """Look up a registered method by key or alias.

    Raises:
        KeyError: If the method is unknown.
    """
    key = _ALIASES.get(str(method).strip().lower())
    if key is None:
        raise KeyError(f"Unknown method {method!r}; registered: {sorted(_REGISTRY)}.")
    return _REGISTRY[key]


def registered_methods() -> pd.DataFrame:
    """Table of registered methods (key, robust, base name, name parameters, aliases)."""
    rows = {
        k: {
            "robust": v.robust,
            "base_name": v.base_name,
            "name_params": v.name_params,
            "aliases": v.aliases,
        }
        for k, v in sorted(_REGISTRY.items())
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def _register_builtin_methods() -> None:
    from drrp.algorithms.dual import DualDRRP
    from drrp.algorithms.pgda import PGDA
    from drrp.algorithms.scp_pga import SCPPGA
    from drrp.optimizers.heuristics import EqualWeight, InverseVolatility
    from drrp.optimizers.risk_parity import NominalRiskParity

    register_method("nominal_rp", NominalRiskParity, base_name="nominal", aliases=("rp", "nominal"))
    register_method("equal_weight", EqualWeight, aliases=("ew",))
    register_method("inverse_vol", InverseVolatility, aliases=("ivol", "inverse_volatility"))
    register_method("dual", DualDRRP, robust=True, aliases=("min_min", "dual_drrp"))
    register_method(
        "scp_pga",
        SCPPGA,
        robust=True,
        name_params=("preset",),
        defaults={"preset": "julia"},
        aliases=("scp",),
    )
    register_method(
        "pgda", PGDA, robust=True, name_params=("preset",), defaults={"preset": "julia"}
    )


_register_builtin_methods()


# -------------------------------------------------------------------------------- specs
def _fmt_float(value: float) -> str:
    """Compact float for names: at least two decimals, no information loss up to 6."""
    text = f"{value:.6f}".rstrip("0")
    whole, _, frac = text.partition(".")
    return f"{whole}.{frac.ljust(2, '0')}"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if callable(obj):
        return f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', repr(obj))}"
    if hasattr(obj, "item"):
        return obj.item()
    return repr(obj)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=_json_default, separators=(",", ":"))


def _short_hash(obj: Any, length: int = 8) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()[:length]


def _name_token(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return _fmt_float(value)
    if isinstance(value, (int, str)):
        token = re.sub(r"[^A-Za-z0-9.-]+", "-", str(value)).strip("-")
        return token[:24] if token else _short_hash(value, 6)
    return _short_hash(value, 6)


@dataclass(frozen=True)
class ModelSpec:
    """Declarative description of one model in a study.

    Args:
        method: Registered method key or alias ("nominal_rp", "equal_weight",
            "inverse_vol", "dual", "scp_pga", "pgda", or a custom registration).
        divergence: Ambiguity divergence for robust methods: a DivergenceType or its string
            value ("KL", "SKL", "JS", "H", "TV").
        omega: Degree of robustness in [0, 1] for robust methods.
        params: Extra keyword arguments for the optimizer (e.g. {"preset": "paper"}).
        name: Optional model folder name; defaults to an automatic name built from the
            divergence, omega and parameters (e.g. "JS_w0.30", "H_w0.30_julia").
    """

    method: str
    divergence: str | None = None
    omega: float | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    name: str | None = None

    @classmethod
    def from_any(cls, spec: ModelSpec | Mapping[str, Any]) -> ModelSpec:
        """Build a ModelSpec from a ModelSpec or a dict with the same keys.

        Raises:
            TypeError: On unknown keys or unsupported input types.
        """
        if isinstance(spec, ModelSpec):
            return spec
        if isinstance(spec, Mapping):
            allowed = {f.name for f in fields(cls)}
            unknown = set(spec) - allowed
            if unknown:
                raise TypeError(
                    f"Unknown ModelSpec keys {sorted(unknown)}; allowed: {sorted(allowed)}."
                )
            return cls(**spec)
        raise TypeError(f"Model specs must be ModelSpec or dict, got {type(spec).__name__}.")

    @property
    def info(self) -> MethodInfo:
        """Registry entry for the method."""
        return get_method(self.method)

    @property
    def model_type(self) -> str:
        """Canonical method key (first folder level)."""
        return self.info.key

    @property
    def effective_params(self) -> dict[str, Any]:
        """Parameters with registry defaults applied."""
        return {**self.info.defaults, **dict(self.params)}

    def validate(self) -> None:
        """Check the spec against the registry and build the optimizer once.

        Raises:
            ValueError: On missing/extra ambiguity settings or invalid names.
            TypeError: On parameters the optimizer does not accept.
        """
        info = self.info
        if info.robust:
            if self.divergence is None or self.omega is None:
                raise ValueError(f"Method {info.key!r} is robust: specify divergence and omega.")
            get_divergence(self.divergence)
            if not 0.0 <= float(self.omega) <= 1.0:
                raise ValueError(f"omega must lie in [0, 1], got {self.omega}.")
        elif self.divergence is not None or self.omega is not None:
            raise ValueError(f"Method {info.key!r} is not robust: do not set divergence/omega.")
        if "name" in self.params:
            raise ValueError("Set the model name with ModelSpec(name=...), not params['name'].")
        if self.name is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", self.name):
            raise ValueError(
                f"Model names may contain only letters, digits, '.', '_' and '-': {self.name!r}."
            )
        self.build()

    @property
    def model_name(self) -> str:
        """Model folder name (second folder level)."""
        if self.name is not None:
            return self.name
        info = self.info
        params = self.effective_params
        parts = (
            [f"{get_divergence(self.divergence).key}_w{_fmt_float(float(self.omega))}"]
            if info.robust
            else []
        )
        parts += [_name_token(params[k]) for k in info.name_params if k in params]
        extras = {
            k: v
            for k, v in sorted(params.items())
            if k not in info.name_params and info.defaults.get(k, object()) != v
        }
        parts += [f"{k}-{_name_token(v)}" for k, v in extras.items()]
        if not parts:
            return info.base_name
        if not info.robust:
            parts.insert(0, info.base_name)
        return "_".join(parts)

    @property
    def model_id(self) -> str:
        """Unique id within a study: "<model_type>/<model_name>"."""
        return f"{self.model_type}/{self.model_name}"

    def to_dict(self) -> dict[str, Any]:
        """Canonical, JSON-serializable description used for hashing and manifests."""
        return {
            "method": self.model_type,
            "divergence": get_divergence(self.divergence).key
            if self.divergence is not None
            else None,
            "omega": float(self.omega) if self.omega is not None else None,
            "params": json.loads(_canonical_json(self.effective_params)),
        }

    def build(self) -> Optimizer:
        """Instantiate the optimizer (its display name is the model id)."""
        info = self.info
        params = {k: v for k, v in self.effective_params.items()}
        if info.robust:
            return info.factory(self.divergence, float(self.omega), name=self.model_id, **params)
        return info.factory(name=self.model_id, **params)


@dataclass(frozen=True)
class DataSpec:
    """Data universe of a study (Ken French industry portfolios).

    Args:
        n_industries: 30 or 49.
        frequency: "weekly" or "daily".
        weighting: "value" or "equal".
    """

    n_industries: int = 30
    frequency: str = "weekly"
    weighting: str = "value"

    def label(self) -> str:
        """Short label, e.g. "ff30vw_weekly"."""
        return (
            f"ff{self.n_industries}{'vw' if self.weighting == 'value' else 'ew'}_{self.frequency}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BacktestSpec:
    """Backtest configuration of a study (see drrp.backtest.engine.BacktestConfig).

    Args:
        start: First out-of-sample date.
        end: Last out-of-sample date; None means all available data ("latest").
        lookback: Estimation window length in periods.
        rebalance_months: Calendar months in which to rebalance.
        estimate_on: "excess" or "total" returns for estimation.
        transaction_cost_bps: Proportional cost per unit turnover (bps).
        on_failure: "raise", "previous" or "equal_weight".
        cv_horizon: Look-ahead periods for the ex-post CV.
    """

    start: str = "2000-01-01"
    end: str | None = None
    lookback: int = 104
    rebalance_months: tuple[int, ...] = (1, 7)
    estimate_on: str = "excess"
    transaction_cost_bps: float = 0.0
    on_failure: str = "raise"
    cv_horizon: int = 52

    def label(self) -> str:
        """Short label, e.g. "lb104_2000-latest" (non-default options appended)."""
        start = pd.Timestamp(self.start).year
        end = pd.Timestamp(self.end).year if self.end is not None else "latest"
        parts = [f"lb{self.lookback}", f"{start}-{end}"]
        if tuple(self.rebalance_months) != (1, 7):
            parts.append("rb" + "-".join(str(m) for m in self.rebalance_months))
        if self.estimate_on != "excess":
            parts.append(self.estimate_on)
        if self.transaction_cost_bps:
            parts.append(f"tc{self.transaction_cost_bps:g}")
        return "_".join(parts)

    def to_config(self, periods_per_year: int) -> BacktestConfig:
        """Engine configuration for this spec."""
        return BacktestConfig(
            start=self.start,
            end=self.end,
            lookback=self.lookback,
            rebalance_months=tuple(self.rebalance_months),
            estimate_on=self.estimate_on,
            transaction_cost_bps=self.transaction_cost_bps,
            on_failure=self.on_failure,
            periods_per_year=periods_per_year,
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["rebalance_months"] = list(self.rebalance_months)
        return d


# ------------------------------------------------------------------------------ results
@dataclass
class StudyResult:
    """Outcome of run_study.

    Args:
        study: Study name.
        directory: Study folder.
        analytics: Model id -> PortfolioAnalytics (in spec order).
        status: Model id -> "loaded", "computed" or "recomputed".
        paths: Model id -> model folder.
        comparison: ModelComparison of the selected models (if analytics=True).
        report_dir: Folder of the comparison report (if analytics=True).
    """

    study: str
    directory: Path
    analytics: dict[str, PortfolioAnalytics]
    status: dict[str, str]
    paths: dict[str, Path]
    comparison: Any = None
    report_dir: Path | None = None

    def status_table(self) -> pd.DataFrame:
        """Model id, status and folder (relative to the study folder) for each model."""
        rel = {k: str(v.relative_to(self.directory)) for k, v in self.paths.items()}
        return pd.DataFrame({"status": self.status, "folder": rel})


# ------------------------------------------------------------------------------- runner
def default_root() -> Path:
    """Default studies root: <repo>/results/studies (or ./results/studies)."""
    repo = _find_repo_root(Path(__file__).resolve().parent)
    return (repo if repo is not None else Path.cwd()) / "results" / "studies"


def _spec_payload(
    model: ModelSpec, backtest: BacktestSpec, data: DataSpec, sources: Mapping[str, Any]
) -> dict:
    return {
        "model": model.to_dict(),
        "backtest": backtest.to_dict(),
        "data": data.to_dict(),
        "data_sources": dict(sources),
    }


def _diff(old: Any, new: Any, prefix: str = "") -> list[str]:
    """Human-readable list of differences between two JSON-like objects."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for key in sorted(set(old) | set(new)):
            out += _diff(old.get(key, "<missing>"), new.get(key, "<missing>"), f"{prefix}{key}.")
        return out
    return [] if old == new else [f"{prefix.rstrip('.')}: {old!r} -> {new!r}"]


def _check_study(
    study_dir: Path, name: str, data: DataSpec, backtest: BacktestSpec, create: bool = True
) -> None:
    """Create study.json (if create), or verify that an existing one matches the specs."""
    path = study_dir / "study.json"
    spec = {"data": data.to_dict(), "backtest": backtest.to_dict()}
    if path.is_file():
        stored = json.loads(path.read_text(encoding="utf-8"))
        old = {"data": stored.get("data"), "backtest": stored.get("backtest")}
        diffs = _diff(old, json.loads(_canonical_json(spec)))
        if diffs:
            raise StudyMismatchError(
                f"Study {name!r} at {study_dir} was created with different specs:\n  "
                + "\n  ".join(diffs)
                + "\nUse a new study name (or omit it to get an automatic name)."
            )
        return
    if not create:
        return
    study_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "study": name,
        **json.loads(_canonical_json(spec)),
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _wants_rerun(rerun: bool | Iterable[str], model_id: str) -> bool:
    if isinstance(rerun, bool):
        return rerun
    return model_id in set(rerun)


def run_study(
    study: str | None,
    models: Sequence[ModelSpec | Mapping[str, Any]],
    backtest: BacktestSpec | Mapping[str, Any] | None = None,
    data: DataSpec | Mapping[str, Any] | None = None,
    analytics: bool = True,
    rerun: bool | Iterable[str] = False,
    n_jobs: int = 1,
    root: Path | str | None = None,
    benchmark: str | None = "auto",
    subperiods: Mapping[str, tuple[str | None, str | None]] | None = None,
    report_name: str = "latest",
    market_data: MarketData | None = None,
    dry_run: bool = False,
) -> StudyResult:
    """Run (or load from cache) a set of models within a study.

    Args:
        study: Study name (folder under root); None builds one from the data and
            backtest labels, e.g. "ff30vw_weekly_lb104_2000-latest".
        models: ModelSpec objects or dicts with keys method, divergence, omega, params, name.
        backtest: BacktestSpec or dict of its fields (default: BacktestSpec()).
        data: DataSpec or dict of its fields (default: DataSpec()).
        analytics: If True, write a comparison report for the selected models.
        rerun: True to recompute every model, or an iterable of model ids
            ("dual/JS_w0.30") to recompute only those; results are overwritten in place.
        n_jobs: Parallel worker processes for the models that need computing.
        root: Studies root folder (default: <repo>/results/studies).
        benchmark: Model id for difference tables and relative wealth; "auto" picks the
            first nominal_rp model if present; None disables benchmark outputs.
        subperiods: Labelled (start, end) sub-periods for extra summary tables; default
            is the paper's 2000-2016 window when it overlaps the backtest.
        report_name: Report folder name under <study>/reports/ (overwritten in place).
        market_data: Pre-loaded MarketData to use instead of loading from the data spec
            (mainly for tests); its metadata["sources"] enters the cache hash.
        dry_run: If True, only report what would happen to each model ("would load",
            "would compute", "would recompute", "MISMATCH: ...") without computing,
            saving, or creating folders.

    Returns:
        StudyResult with analytics, statuses, paths and (optionally) the comparison.

    Raises:
        CacheMismatchError: If a saved model's settings differ and it is not being rerun.
        StudyMismatchError: If the study folder exists with different data/backtest specs.
        ValueError: On invalid or duplicate model specs.
    """
    backtest = backtest if isinstance(backtest, BacktestSpec) else BacktestSpec(**(backtest or {}))
    data = data if isinstance(data, DataSpec) else DataSpec(**(data or {}))
    specs = [ModelSpec.from_any(m) for m in models]
    if not specs:
        raise ValueError("No models given.")
    for spec in specs:
        spec.validate()
    ids = [s.model_id for s in specs]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate model ids {duplicates}; give distinct names via ModelSpec(name=...)."
        )
    if not isinstance(rerun, bool):
        unknown = set(rerun) - set(ids)
        if unknown:
            raise ValueError(f"rerun lists unknown model ids {sorted(unknown)}; available: {ids}.")

    name = study or f"{data.label()}_{backtest.label()}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        raise ValueError(
            f"Study names may contain only letters, digits, '.', '_' and '-': {name!r}."
        )
    study_dir = Path(root) if root is not None else default_root()
    study_dir = study_dir / name
    _check_study(study_dir, name, data, backtest, create=not dry_run)

    if market_data is None:
        market_data = load_industry_returns(data.n_industries, data.frequency, data.weighting)
    sources = market_data.metadata.get("sources", {})

    analytics_by_id: dict[str, PortfolioAnalytics] = {}
    status: dict[str, str] = {}
    paths: dict[str, Path] = {}
    to_run: list[tuple[ModelSpec, str, str]] = []
    for spec in specs:
        path = study_dir / spec.model_type / spec.model_name
        paths[spec.model_id] = path
        payload = _spec_payload(spec, backtest, data, sources)
        spec_hash = _short_hash(payload, 12)
        manifest = path / "manifest.json"
        if manifest.is_file():
            stored = json.loads(manifest.read_text(encoding="utf-8")).get("run", {})
            if _wants_rerun(rerun, spec.model_id):
                to_run.append((spec, spec_hash, "recomputed"))
            elif stored.get("spec_hash") == spec_hash:
                if dry_run:
                    status[spec.model_id] = "would load"
                    continue
                analytics_by_id[spec.model_id] = PortfolioAnalytics.load(path)
                status[spec.model_id] = "loaded"
            else:
                diffs = _diff(stored.get("spec", {}), json.loads(_canonical_json(payload)))
                if dry_run:
                    status[spec.model_id] = "MISMATCH: " + "; ".join(diffs or ["no stored spec"])
                    continue
                raise CacheMismatchError(
                    f"{spec.model_id} is saved at {path} with different settings:\n  "
                    + "\n  ".join(diffs or ["(no stored spec; saved by an older version)"])
                    + f"\nRerun it (rerun=['{spec.model_id}'] or rerun=True) or give the model a new name."
                )
        else:
            if path.exists() and any(path.iterdir()) and not _wants_rerun(rerun, spec.model_id):
                if dry_run:
                    status[spec.model_id] = "MISMATCH: files without manifest (incomplete save)"
                    continue
                raise CacheMismatchError(
                    f"{path} contains files but no manifest (incomplete save). "
                    f"Rerun {spec.model_id} to overwrite it."
                )
            to_run.append((spec, spec_hash, "recomputed" if path.exists() else "computed"))

    if dry_run:
        for spec, _, how in to_run:
            status[spec.model_id] = "would " + how.replace("computed", "compute")
        return StudyResult(
            study=name,
            directory=study_dir,
            analytics={},
            status={i: status[i] for i in ids},
            paths=paths,
        )

    if to_run:
        config = backtest.to_config(market_data.periods_per_year)
        backtester = Backtester(
            market_data.returns,
            market_data.risk_free,
            config,
            metadata=market_data.metadata,
            cv_horizon=backtest.cv_horizon,
        )
        t0 = time.perf_counter()
        results = backtester.run_many(
            [s.build() for s, _, _ in to_run], analytics=True, n_jobs=n_jobs
        )
        logger.info("Computed %d model(s) in %.1fs", len(to_run), time.perf_counter() - t0)
        for spec, spec_hash, how in to_run:
            result = results[spec.model_id].analytics
            result.metadata["run"] = {
                "study": name,
                "model_id": spec.model_id,
                "model_type": spec.model_type,
                "model_name": spec.model_name,
                "spec_hash": spec_hash,
                "spec": json.loads(_canonical_json(_spec_payload(spec, backtest, data, sources))),
            }
            result.save(paths[spec.model_id], overwrite=True)
            analytics_by_id[spec.model_id] = result
            status[spec.model_id] = how

    ordered = {i: analytics_by_id[i] for i in ids}
    outcome = StudyResult(
        study=name,
        directory=study_dir,
        analytics=ordered,
        status={i: status[i] for i in ids},
        paths=paths,
    )
    if analytics:
        outcome.comparison, outcome.report_dir = _write_report(
            ordered, specs, study_dir / "reports" / report_name, benchmark, subperiods
        )
    return outcome


# ------------------------------------------------------------------------------- report
def _write_report(
    models: Mapping[str, PortfolioAnalytics],
    specs: Sequence[ModelSpec],
    report_dir: Path,
    benchmark: str | None,
    subperiods: Mapping[str, tuple[str | None, str | None]] | None,
):
    """Comparison tables and figures for the selected models (overwritten in place)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from drrp.comparison import ModelComparison
    from drrp.viz.plots import MAX_SERIES

    cmp = ModelComparison(models)
    if benchmark == "auto":
        benchmark = next((s.model_id for s in specs if s.model_type == "nominal_rp"), None)
    elif benchmark is not None and benchmark not in models:
        raise ValueError(
            f"Benchmark {benchmark!r} is not among the selected models {list(models)}."
        )

    first = min(m.timeseries.index[0] for m in models.values())
    last = max(m.timeseries.index[-1] for m in models.values())
    if subperiods is None:
        subperiods = {
            label: (s, e)
            for label, (s, e) in PAPER_SUBPERIOD.items()
            if pd.Timestamp(e) < last
            and pd.Timestamp(s) <= pd.Timestamp(e)
            and first < pd.Timestamp(e)
        }

    tables_dir, figures_dir = report_dir / "tables", report_dir / "figures"
    tables = {"summary_full": cmp.summary_table()}
    for label, (s, e) in subperiods.items():
        tables[f"summary_{label}"] = cmp.summary_table(start=s, end=e)
    if benchmark is not None and len(models) > 1:
        tables["difference_vs_benchmark_full"] = cmp.difference_table(benchmark)
        for label, (s, e) in subperiods.items():
            tables[f"difference_vs_benchmark_{label}"] = cmp.difference_table(
                benchmark, start=s, end=e
            )
    tables["annual_returns"] = cmp.annual_returns_table()
    tables["parameters"] = cmp.parameters_table()
    for label, table in tables.items():
        cmp.export_table(table, tables_dir / f"{label}.csv")
        if label not in ("parameters", "annual_returns"):
            cmp.export_table(table.T, tables_dir / f"{label}.md")

    names = cmp.names
    if len(names) <= MAX_SERIES:
        cmp.plot_wealth(path=figures_dir / "wealth.png")
        cmp.plot_drawdowns(path=figures_dir / "drawdowns.png")
        if benchmark is not None and len(names) > 1:
            cmp.plot_relative_wealth(benchmark, path=figures_dir / "relative_wealth.png")
    robust = [s for s in specs if s.info.robust]
    if benchmark is not None and robust:
        groups: dict[str, list[str]] = {}
        for s in robust:
            groups.setdefault(f"{s.model_type} {get_divergence(s.divergence).key}", []).append(
                s.model_id
            )
        if all(len(v) <= MAX_SERIES for v in groups.values()):
            for label, (s, e) in {"full": (None, None), **subperiods}.items():
                cmp.plot_relative_wealth_grid(
                    benchmark,
                    groups,
                    start=s,
                    end=e,
                    title=f"Wealth relative to {benchmark} ({label})",
                    path=figures_dir / f"relative_wealth_grid_{label}.png",
                )
    cmp.plot_metric("Sharpe ratio", path=figures_dir / "sharpe_full.png")
    cmp.plot_metric("Avg. turnover", path=figures_dir / "turnover_full.png")
    for label, (s, e) in subperiods.items():
        cmp.plot_metric("Sharpe ratio", start=s, end=e, path=figures_dir / f"sharpe_{label}.png")
    plt.close("all")
    (report_dir / "models.json").write_text(json.dumps(list(models), indent=2), encoding="utf-8")
    return cmp, report_dir


__all__ = [
    "BacktestSpec",
    "CacheMismatchError",
    "DataSpec",
    "MethodInfo",
    "ModelSpec",
    "StudyMismatchError",
    "StudyResult",
    "get_method",
    "register_method",
    "registered_methods",
    "run_study",
]
