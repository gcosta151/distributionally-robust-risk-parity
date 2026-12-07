"""Benchmarks for the project website (site/numerical-experiments.qmd).

Three sections, each resumable (rows are appended to CSV files under
results/site_benchmarks/ and finished rows are skipped on the next call):

    accuracy   FF30 rebalance windows (2000 onward), JS / H / TV at omega = 0.3:
               solve time and saddle-point gap of the min-min program (Dual) and of
               the ported algorithms (SCP-PGA and PGDA).
    scale      Synthetic factor returns (n, T) = (100, 200) and (200, 400), three seeds:
               Dual vs SCP-PGA.
    report     Builds the published tables (Markdown includes) and figures under
               site/assets/benchmarks/ from the CSV files above and from the cached
               FF30 study (run_study.py studies/ff30_drrp.py).

Usage:
    python experiments/e2_site_benchmarks.py accuracy --budget 150
    python experiments/e2_site_benchmarks.py scale --budget 150
    python experiments/e2_site_benchmarks.py report
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import platform
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from drrp.algorithms.diagnostics import saddle_point_gap
from drrp.algorithms.dual import DualDRRP
from drrp.algorithms.pgda import PGDA
from drrp.algorithms.scp_pga import SCPPGA
from drrp.ambiguity.sets import AmbiguitySet
from drrp.backtest.schedule import rebalance_dates
from drrp.comparison import ModelComparison
from drrp.data.loader import load_industry_returns
from drrp.data.synthetic import paper_factor_returns
from drrp.optimizers.base import AllocationProblem, Optimizer
from drrp.viz.plots import plot_lines, save_figure

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "site_benchmarks"
OUT = ROOT / "site" / "assets" / "benchmarks"
STUDY = ROOT / "results" / "studies" / "ff30vw_weekly_lb104_2000-latest"

OMEGA = 0.30
DIVERGENCES = ("JS", "H", "TV")
LOOKBACK = 104

METHODS: dict[str, Callable[[str], Optimizer]] = {
    "Min-min (conic)": lambda d: DualDRRP(d, OMEGA, diagnostics=False),
    "SCP-PGA (Julia settings)": lambda d: SCPPGA(d, OMEGA, preset="julia"),
    "SCP-PGA (paper settings)": lambda d: SCPPGA(d, OMEGA, preset="paper"),
    "PGDA (Julia settings)": lambda d: PGDA(d, OMEGA, preset="julia"),
}
SCALE_METHODS = ("Min-min (conic)", "SCP-PGA (Julia settings)")
SIZES = ((100, 200), (200, 400))
SEEDS = (0, 1, 2)


def _run_one(method: str, div: str, window: pd.DataFrame) -> dict:
    """Solve one window and certify the result with the saddle-point gap."""
    opt = METHODS[method](div)
    row = {"method": method, "divergence": div, "n": window.shape[1], "T": window.shape[0]}
    try:
        sol = opt.solve(AllocationProblem(window))
    except Exception as exc:  # recorded, not raised: a failure is a benchmark result
        return {**row, "status": f"failed: {type(exc).__name__}", "solve_time": np.nan}
    amb = AmbiguitySet(div, OMEGA, window.shape[0])
    gap = saddle_point_gap(window, amb, np.asarray(sol.info["p"]), 1.0)
    weights = {f"w{i}": float(v) for i, v in enumerate(sol.weights.to_numpy())}
    return {
        **row,
        "status": sol.status,
        "solve_time": sol.solve_time,
        "gap": gap["gap"],
        "rel_gap": gap["relative_gap"],
        **weights,
    }


def _resume(path: Path, keys: list[str]) -> tuple[pd.DataFrame, set]:
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=keys)
    return done, set(map(tuple, done[keys].astype(str).to_numpy()))


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        frame = pd.concat([old, frame], ignore_index=True)
    frame.to_csv(path, index=False)


def run_accuracy(budget: float) -> None:
    data = load_industry_returns(30, "weekly", "value")
    excess = data.returns.sub(data.risk_free, axis=0)
    dates = rebalance_dates(data.returns.index, "2000-01-01")
    path = RAW / "accuracy.csv"
    keys = ["date", "divergence", "method"]
    _, done = _resume(path, keys)
    t0 = time.perf_counter()
    for date in dates:
        pos = excess.index.get_loc(date)
        window = excess.iloc[pos - LOOKBACK : pos]
        for div in DIVERGENCES:
            for method in METHODS:
                key = (str(date.date()), div, method)
                if key in done:
                    continue
                if time.perf_counter() - t0 > budget:
                    print(f"budget reached; {len(done)} rows done")
                    return
                _append(path, {"date": key[0], **_run_one(method, div, window)})
                done.add(key)
    print(f"accuracy complete: {len(done)} rows")


def run_scale(budget: float) -> None:
    path = RAW / "scale.csv"
    keys = ["n", "T", "seed", "divergence", "method"]
    _, done = _resume(path, keys)
    t0 = time.perf_counter()
    for n, T in SIZES:
        for seed in SEEDS:
            window = paper_factor_returns(n_assets=n, n_scenarios=T, seed=seed)
            for div in DIVERGENCES:
                for method in SCALE_METHODS:
                    key = (str(n), str(T), str(seed), div, method)
                    if key in done:
                        continue
                    if time.perf_counter() - t0 > budget:
                        print(f"budget reached; {len(done)} rows done")
                        return
                    row = _run_one(method, div, window)
                    row = {k: v for k, v in row.items() if not k.startswith("w")}
                    _append(path, {"seed": seed, **row})
                    done.add(key)
    print(f"scale complete: {len(done)} rows")


def _max_weight_diff(acc: pd.DataFrame) -> pd.Series:
    """Largest absolute weight difference to the min-min solution, per row."""
    wcols = [c for c in acc.columns if c.startswith("w") and c[1:].isdigit()]
    ref = acc[acc["method"] == "Min-min (conic)"].set_index(["date", "divergence"])[wcols]
    joined = acc.join(ref, on=["date", "divergence"], rsuffix="_ref")
    return (
        (joined[wcols].to_numpy() - joined[[f"{c}_ref" for c in wcols]].to_numpy())
        .__abs__()
        .max(axis=1)
    )


def _sci(v: float) -> str:
    """Scientific notation; exact zeros (gap below numerical precision, clipped) shown as 0."""
    return "0" if v == 0 else f"{v:.1e}"


def build_report() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    md_table = ModelComparison.to_markdown

    # Accuracy on FF30 windows.
    acc = pd.read_csv(RAW / "accuracy.csv")
    acc["max_dw"] = _max_weight_diff(acc)
    ok = acc[
        acc["status"].isin(["optimal", "optimal_inaccurate"]) | acc["status"].str.startswith("max")
    ]
    table = pd.DataFrame(
        {
            "Median time (ms)": acc.groupby("method")["solve_time"].median() * 1e3,
            "Median relative gap": ok.groupby("method")["rel_gap"].median(),
            "Max relative gap": ok.groupby("method")["rel_gap"].max(),
            "Gap > 1e-4 (% of solves)": ok.groupby("method")["rel_gap"].apply(
                lambda g: 100 * (g > 1e-4).mean()
            ),
            "Max weight diff. vs min-min (pp)": acc.groupby("method")["max_dw"].max() * 100,
            "Solves": acc.groupby("method").size(),
        }
    ).reindex(list(METHODS))
    table.index.name = "Method"
    fmt = table.copy().astype(object)
    for col in fmt.columns:
        if "gap" in col.lower() and "%" not in col:
            fmt[col] = table[col].map(_sci)
        elif col == "Solves":
            fmt[col] = table[col].map(lambda v: f"{int(v)}")
        else:
            fmt[col] = table[col].map(lambda v: f"{v:.2f}")
    (OUT / "accuracy.md").write_text(md_table(fmt) + "\n")

    # Scale on synthetic data, plus the FF30 medians for the smallest size.
    sc = pd.read_csv(RAW / "scale.csv")
    ff = acc[acc["method"].isin(SCALE_METHODS)].assign(n=30, T=LOOKBACK)
    both = pd.concat([ff, sc], ignore_index=True)
    grouped = both.groupby(["n", "T", "method"])
    speed = grouped["solve_time"].median().unstack("method")[list(SCALE_METHODS)]
    gaps = grouped["rel_gap"].max().unstack("method")[list(SCALE_METHODS)]
    rows = []
    for (n, T), r in speed.iterrows():
        g = gaps.loc[(n, T)]
        rows.append(
            {
                "Problem (n assets, T scenarios)": f"n = {n}, T = {T}"
                + (" (FF30)" if n == 30 else ""),
                "Min-min: median time (s)": f"{r[SCALE_METHODS[0]]:.3f}",
                "SCP-PGA: median time (s)": f"{r[SCALE_METHODS[1]]:.3f}",
                "Speed-up": f"{r[SCALE_METHODS[1]] / r[SCALE_METHODS[0]]:.1f}x",
                "Min-min: max rel. gap": _sci(g[SCALE_METHODS[0]]),
                "SCP-PGA: max rel. gap": _sci(g[SCALE_METHODS[1]]),
            }
        )
    st = pd.DataFrame(rows).set_index("Problem (n assets, T scenarios)")
    (OUT / "speed.md").write_text(md_table(st) + "\n")
    series = {m: speed[m].droplevel("T") for m in SCALE_METHODS}
    fig = plot_lines(
        series,
        title="Median solve time per portfolio (JS, Hellinger, TV; omega = 0.3)",
        ylabel="Seconds (log scale)",
        log_scale=True,
        markers=True,
    )
    ax = fig.axes[0]
    ax.set_xticks(
        [30, 100, 200], ["n = 30\nT = 104 (FF30)", "n = 100\nT = 200", "n = 200\nT = 400"]
    )
    ax.set_xlabel("Problem size (assets n, scenarios T)", color="#6b6b6b", fontsize=9)
    save_figure(fig, OUT / "speed.png")

    # Walk-forward backtest from the cached FF30 study.
    models = {
        "nominal_rp/nominal": "Nominal risk parity",
        "equal_weight/equal_weight": "Equal weight",
        **{f"dual/{d}_w0.30": f"DRRP min-min, {d}" for d in ("KL", "SKL", "JS", "H", "TV")},
        **{f"scp_pga/{d}_w0.30_julia": f"DRRP SCP-PGA, {d}" for d in ("JS", "H", "TV")},
    }
    cmp = ModelComparison.from_directory(STUDY, names=list(models))
    metrics = [
        "Ann. excess return, geom. (%)",
        "Ann. volatility (%)",
        "Sharpe ratio",
        "Max drawdown (%)",
        "Avg. turnover",
        "Avg. ex-post CV",
        "Avg. solve time (s)",
    ]
    summary = cmp.summary_table(metrics=metrics).T.rename(index=models)
    summary.index.name = "Portfolio"
    first, last = cmp.wealth_table().index[[0, -1]]
    (OUT / "backtest.md").write_text(md_table(summary) + "\n")
    (OUT / "backtest_period.md").write_text(f"{first:%B %Y} to {last:%B %Y}")
    rel = cmp.relative_wealth_table("nominal_rp/nominal", models=list(models)[2:7])
    plot_lines(
        {models[c]: rel[c] for c in rel},
        title="Wealth relative to nominal risk parity (omega = 0.3)",
        ylabel="Relative wealth (%)",
        zero_line=True,
        path=OUT / "relative_wealth.png",
    )

    # Provenance.
    pkgs = ["numpy", "pandas", "scipy", "cvxpy", "clarabel"]
    versions = ", ".join(f"{p} {md.version(p)}" for p in pkgs)
    (OUT / "environment.md").write_text(
        f"Python {platform.python_version()}, {versions}; generated {pd.Timestamp.today():%Y-%m-%d}."
    )
    print(f"report written to {OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("section", choices=["accuracy", "scale", "report"])
    parser.add_argument("--budget", type=float, default=float("inf"), help="seconds per call")
    args = parser.parse_args()
    {
        "accuracy": lambda: run_accuracy(args.budget),
        "scale": lambda: run_scale(args.budget),
        "report": build_report,
    }[args.section]()


if __name__ == "__main__":
    main()
