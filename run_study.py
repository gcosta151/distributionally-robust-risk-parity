"""Entry point: run (or load from cache) the models of a study and build its report.

A study file is a Python module that defines STUDY, a dict of run_study arguments:

    from drrp.runner import BacktestSpec, DataSpec, ModelSpec
    STUDY = {
        "study": "ff30_drrp",                      # optional; None -> automatic name
        "data": DataSpec(n_industries=30),
        "backtest": BacktestSpec(start="2000-01-01"),
        "models": [
            ModelSpec("nominal_rp"),
            ModelSpec("dual", divergence="JS", omega=0.30),
            {"method": "scp_pga", "divergence": "H", "omega": 0.30, "params": {"preset": "paper"}},
        ],
    }

Models are saved under results/studies/<study>/<model_type>/<model_name>/ and loaded on
later runs if their settings (spec hash) are unchanged.

Usage (from the repository root):
    python run_study.py studies/ff30_drrp.py                       # load cached, compute new, report
    python run_study.py studies/ff30_drrp.py --dry-run             # show what would happen
    python run_study.py studies/ff30_drrp.py --rerun               # recompute all (overwrite)
    python run_study.py studies/ff30_drrp.py --rerun dual/JS_w0.30 # recompute selected models
    python run_study.py studies/ff30_drrp.py --only nominal_rp/nominal dual/JS_w0.30
    python run_study.py studies/ff30_drrp.py --no-analytics --n-jobs 4
    python run_study.py --list-methods
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path

import pandas as pd

from drrp.runner import ModelSpec, registered_methods, run_study


def load_study(path: Path) -> dict:
    """Import a study file and return its STUDY dict."""
    spec = importlib.util.spec_from_file_location(f"study_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import study file {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    study = getattr(module, "STUDY", None)
    if not isinstance(study, dict) or "models" not in study:
        raise SystemExit(f"{path} must define STUDY = {{..., 'models': [...]}}.")
    return dict(study)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, run the study and print a status table."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("study_file", nargs="?", type=Path, help="Python file defining STUDY.")
    parser.add_argument(
        "--rerun",
        nargs="*",
        default=None,
        metavar="MODEL_ID",
        help="Recompute and overwrite: all models (no ids) or the listed model ids.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        metavar="MODEL_ID",
        help="Restrict the run (and report) to these model ids.",
    )
    parser.add_argument("--no-analytics", action="store_true", help="Skip the comparison report.")
    parser.add_argument(
        "--dry-run", action="store_true", help="Show load/compute status without running."
    )
    parser.add_argument("--n-jobs", type=int, default=None, help="Parallel worker processes.")
    parser.add_argument(
        "--root", type=Path, default=None, help="Studies root (default: results/studies)."
    )
    parser.add_argument("--report-name", default=None, help="Report folder name (default: latest).")
    parser.add_argument(
        "--list-methods", action="store_true", help="List registered methods and exit."
    )
    args = parser.parse_args(argv)

    if args.list_methods:
        print(registered_methods().to_string())
        return 0
    if args.study_file is None:
        parser.error("study_file is required (or use --list-methods).")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    study = load_study(args.study_file)
    if args.only:
        specs = [ModelSpec.from_any(m) for m in study["models"]]
        selected = [s for s in specs if s.model_id in set(args.only)]
        missing = set(args.only) - {s.model_id for s in selected}
        if missing:
            ids = [s.model_id for s in specs]
            raise SystemExit(f"--only: unknown model ids {sorted(missing)}; study has {ids}.")
        study["models"] = selected
    if args.rerun is not None:
        study["rerun"] = True if len(args.rerun) == 0 else args.rerun
    if args.no_analytics:
        study["analytics"] = False
    for key, value in (
        ("n_jobs", args.n_jobs),
        ("root", args.root),
        ("report_name", args.report_name),
    ):
        if value is not None:
            study[key] = value
    study["dry_run"] = args.dry_run

    result = run_study(**study)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 120)
    print(f"\nStudy {result.study}  ({result.directory})")
    print(result.status_table().to_string())
    if result.comparison is not None:
        metrics = [
            "Ann. excess return, geom. (%)",
            "Ann. volatility (%)",
            "Sharpe ratio",
            "Avg. turnover",
        ]
        print("\n" + result.comparison.summary_table(metrics=metrics).T.round(3).to_string())
        print(f"\nReport: {result.report_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
