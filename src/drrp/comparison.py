"""Compare portfolio analytics across models: tables and figures.

Load analytics saved by the backtester (one directory per model) or take them from
in-memory backtest results, then build comparison tables (Table 5 style summaries,
sub-period summaries, differences to a benchmark, annual returns, per-rebalance
diagnostics) and figures (wealth, relative wealth, Fig. 2 style small multiples,
drawdowns, metric bars, weights heatmaps).

Example:
    >>> cmp = ModelComparison.from_directory("results/my_run")
    >>> cmp.summary_table(end="2016-12-31")
    >>> cmp.plot_relative_wealth_grid("NominalRP", cmp.groups_by("divergence"))
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from drrp.backtest.analytics import SUMMARY_METRICS, PortfolioAnalytics
from drrp.backtest.results import BacktestResult
from drrp.viz.plots import (
    MAX_SERIES,
    color_map,
    plot_bars,
    plot_heatmap,
    plot_lines,
    plot_small_multiples,
)

Date = pd.Timestamp | str | None


def _slice(frame: pd.DataFrame | pd.Series, start: Date, end: Date):
    if start is not None:
        frame = frame.loc[frame.index >= pd.Timestamp(start)]
    if end is not None:
        frame = frame.loc[frame.index <= pd.Timestamp(end)]
    return frame


class ModelComparison:
    """A collection of PortfolioAnalytics with comparison tables and plots.

    Args:
        models: PortfolioAnalytics objects (iterable) or a mapping name -> analytics.
            Display order (and color assignment) follows the input order.

    Raises:
        ValueError: If names are duplicated or the collection is empty.
    """

    def __init__(
        self, models: Mapping[str, PortfolioAnalytics] | Iterable[PortfolioAnalytics]
    ) -> None:
        items = list(models.values()) if isinstance(models, Mapping) else list(models)
        if not items:
            raise ValueError("ModelComparison needs at least one model.")
        names = [m.name for m in items]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate model names: {names}.")
        self._models: dict[str, PortfolioAnalytics] = {m.name: m for m in items}

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_directory(
        cls, directory: Path | str, names: Sequence[str] | None = None
    ) -> ModelComparison:
        """Load all models saved under a directory (any depth, one manifest.json each).

        Args:
            directory: Root directory (e.g. a backtest's save_to directory).
            names: Optional model names to load, in the desired display order.

        Returns:
            ModelComparison.

        Raises:
            FileNotFoundError: If no saved models are found, or a requested name is missing.
        """
        directory = Path(directory)
        found = {}
        for manifest in sorted(directory.rglob("manifest.json")):
            analytics = PortfolioAnalytics.load(manifest.parent)
            found[analytics.name] = analytics
        if not found:
            raise FileNotFoundError(f"No saved models (manifest.json) under {directory}.")
        if names is None:
            return cls(found)
        missing = [n for n in names if n not in found]
        if missing:
            raise FileNotFoundError(
                f"Models {missing} not found under {directory}; available: {sorted(found)}."
            )
        return cls([found[n] for n in names])

    @classmethod
    def from_results(cls, results: Mapping[str, BacktestResult]) -> ModelComparison:
        """Build from in-memory backtest results (each must carry analytics)."""
        missing = [n for n, r in results.items() if r.analytics is None]
        if missing:
            raise ValueError(
                f"Results {missing} have no analytics; run the backtest with analytics=True."
            )
        return cls([r.analytics for r in results.values()])

    # --------------------------------------------------------------- collection
    @property
    def names(self) -> list[str]:
        """Model names in display order."""
        return list(self._models)

    def __len__(self) -> int:
        return len(self._models)

    def __getitem__(self, name: str) -> PortfolioAnalytics:
        return self._models[name]

    def __iter__(self):
        return iter(self._models.values())

    def __repr__(self) -> str:
        return f"ModelComparison({self.names})"

    def select(self, names: Sequence[str]) -> ModelComparison:
        """Return a comparison restricted to (and ordered by) the given names."""
        missing = [n for n in names if n not in self._models]
        if missing:
            raise KeyError(f"Unknown models {missing}.")
        return ModelComparison([self._models[n] for n in names])

    def add(self, analytics: PortfolioAnalytics) -> None:
        """Add a model (name must be new)."""
        if analytics.name in self._models:
            raise ValueError(f"Model {analytics.name!r} already present.")
        self._models[analytics.name] = analytics

    def parameters_table(self) -> pd.DataFrame:
        """Optimizer class and parameters of each model (models x parameters)."""
        rows = {}
        for name, m in self._models.items():
            opt = m.metadata.get("optimizer", {})
            rows[name] = {"class": opt.get("class"), **opt.get("params", {})}
        return pd.DataFrame.from_dict(rows, orient="index")

    def groups_by(
        self, parameter: str, models: Sequence[str] | None = None
    ) -> dict[str, list[str]]:
        """Group model names by an optimizer parameter (e.g. "divergence" or "omega").

        Models without the parameter are skipped.

        Args:
            parameter: Parameter name in the optimizer description.
            models: Optional subset of models.

        Returns:
            Mapping parameter value (as string) -> model names (display order).
        """
        params = self.parameters_table()
        if parameter not in params.columns:
            raise KeyError(f"No model has parameter {parameter!r}.")
        groups: dict[str, list[str]] = {}
        for name in models or self.names:
            value = params.loc[name, parameter]
            if pd.isna(value):
                continue
            groups.setdefault(str(value), []).append(name)
        return groups

    # ------------------------------------------------------------------- tables
    def summary_table(
        self,
        start: Date = None,
        end: Date = None,
        metrics: Sequence[str] | None = None,
        models: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Summary metrics (rows) by model (columns) over an optional sub-period.

        Args:
            start: Sub-period start (inclusive); wealth is re-based there.
            end: Sub-period end (inclusive).
            metrics: Subset of SUMMARY_METRICS (default: all).
            models: Subset of models (default: all, display order).

        Returns:
            DataFrame metrics x models.
        """
        names = list(models or self.names)
        table = pd.concat([self._models[n].summarize(start, end) for n in names], axis=1)
        table.columns = names
        if metrics is not None:
            unknown = set(metrics) - set(SUMMARY_METRICS)
            if unknown:
                raise KeyError(
                    f"Unknown metrics {sorted(unknown)}; available: {list(SUMMARY_METRICS)}."
                )
            table = table.loc[list(metrics)]
        return table

    def subperiod_tables(
        self, periods: Mapping[str, tuple[Date, Date]], metrics: Sequence[str] | None = None
    ) -> dict[str, pd.DataFrame]:
        """Summary tables for several labelled sub-periods, e.g. {"2007-2011": ("2007", "2011-12-31")}."""
        return {label: self.summary_table(s, e, metrics) for label, (s, e) in periods.items()}

    def difference_table(
        self,
        benchmark: str,
        start: Date = None,
        end: Date = None,
        metrics: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Summary metrics of each model minus the benchmark's (benchmark column dropped)."""
        if benchmark not in self._models:
            raise KeyError(f"Unknown benchmark {benchmark!r}.")
        table = self.summary_table(start, end, metrics)
        return table.sub(table[benchmark], axis=0).drop(columns=benchmark)

    def wealth_table(
        self, start: Date = None, end: Date = None, models: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Cumulative wealth by model, re-based to 1 at the start of the window."""
        cols = {}
        for n in models or self.names:
            r = _slice(self._models[n].returns, start, end)
            cols[n] = (1.0 + r).cumprod()
        return pd.DataFrame(cols)

    def relative_wealth_table(
        self,
        benchmark: str,
        start: Date = None,
        end: Date = None,
        models: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Relative wealth (W_i / W_benchmark - 1) x 100 for each non-benchmark model (Fig. 2)."""
        names = [n for n in (models or self.names) if n != benchmark]
        wealth = self.wealth_table(start, end, [benchmark, *names])
        return 100.0 * wealth[names].div(wealth[benchmark], axis=0).sub(1.0)

    def drawdown_table(
        self, start: Date = None, end: Date = None, models: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Drawdowns (%) by model within the window."""
        wealth = self.wealth_table(start, end, models)
        peak = np.maximum(wealth.cummax(), 1.0)
        return 100.0 * (wealth / peak - 1.0)

    def annual_returns_table(self, models: Sequence[str] | None = None) -> pd.DataFrame:
        """Calendar-year total returns (%) by model."""
        return 100.0 * pd.DataFrame(
            {n: self._models[n].annual_returns for n in models or self.names}
        )

    def rebalance_table(self, column: str, models: Sequence[str] | None = None) -> pd.DataFrame:
        """A per-rebalance quantity by model (e.g. "turnover", "ex_post_cv", "iterations").

        Raises:
            KeyError: If no selected model reports the column.
        """
        cols = {
            n: self._models[n].rebalances[column]
            for n in models or self.names
            if column in self._models[n].rebalances.columns
        }
        if not cols:
            raise KeyError(f"No model reports per-rebalance column {column!r}.")
        return pd.DataFrame(cols)

    # ------------------------------------------------------------------- export
    @staticmethod
    def to_markdown(table: pd.DataFrame, float_format: str = "{:.3f}") -> str:
        """Render a table as GitHub-flavoured Markdown (no extra dependencies).

        Pipe characters in labels and values are escaped so the table structure holds.
        """

        def esc(text) -> str:
            return str(text).replace("|", r"\|")

        def fmt(v) -> str:
            if isinstance(v, (float, np.floating)):
                return "" if np.isnan(v) else float_format.format(v)
            return esc(v)

        labels = [esc(table.index.name or "")] + [esc(c) for c in table.columns]
        header = "| " + " | ".join(labels) + " |"
        rule = "|" + "|".join(["---"] * (table.shape[1] + 1)) + "|"
        body = [
            "| " + " | ".join([esc(idx)] + [fmt(v) for v in row]) + " |"
            for idx, row in table.iterrows()
        ]
        return "\n".join([header, rule, *body])

    def export_table(
        self, table: pd.DataFrame, path: Path | str, float_format: str = "{:.3f}"
    ) -> Path:
        """Write a table to .csv or .md (by extension)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".csv":
            table.to_csv(path)
        elif path.suffix == ".md":
            path.write_text(self.to_markdown(table, float_format) + "\n", encoding="utf-8")
        else:
            raise ValueError(f"Unsupported table format {path.suffix!r}; use .csv or .md.")
        return path

    # -------------------------------------------------------------------- plots
    def _colors(self, names: Sequence[str]) -> dict[str, str]:
        """Colors follow the model: global assignment if <= 8 models, else per subset."""
        if len(self._models) <= MAX_SERIES:
            full = color_map(self.names)
            return {n: full[n] for n in names}
        return color_map(names)

    def plot_wealth(
        self,
        models: Sequence[str] | None = None,
        start: Date = None,
        end: Date = None,
        log_scale: bool = True,
        title: str = "Cumulative wealth",
        path: Path | str | None = None,
    ):
        """Wealth evolution (start = 1) of the selected models."""
        wealth = self.wealth_table(start, end, models)
        return plot_lines(
            {c: wealth[c] for c in wealth},
            title=title,
            ylabel="Wealth (start = 1)",
            colors=self._colors(list(wealth.columns)),
            log_scale=log_scale,
            path=path,
        )

    def plot_relative_wealth(
        self,
        benchmark: str,
        models: Sequence[str] | None = None,
        start: Date = None,
        end: Date = None,
        title: str | None = None,
        path: Path | str | None = None,
    ):
        """Relative wealth (%) of each model versus a benchmark (Fig. 2 panel)."""
        rel = self.relative_wealth_table(benchmark, start, end, models)
        return plot_lines(
            {c: rel[c] for c in rel},
            title=title or f"Wealth relative to {benchmark}",
            ylabel="Relative wealth (%)",
            colors=self._colors(list(rel.columns)),
            zero_line=True,
            path=path,
        )

    def plot_relative_wealth_grid(
        self,
        benchmark: str,
        groups: Mapping[str, Sequence[str]],
        start: Date = None,
        end: Date = None,
        ncols: int = 3,
        title: str | None = None,
        path: Path | str | None = None,
    ):
        """Small multiples of relative wealth, one panel per group (Fig. 2 style).

        Args:
            benchmark: Benchmark model.
            groups: Panel title -> model names (e.g. groups_by("divergence")).
            start: Window start.
            end: Window end.
            ncols: Panels per row.
            title: Overall title.
            path: Optional output path.
        """
        panels = {}
        for label, names in groups.items():
            rel = self.relative_wealth_table(
                benchmark, start, end, [n for n in names if n != benchmark]
            )
            panels[str(label)] = {c: rel[c] for c in rel}
        return plot_small_multiples(
            panels,
            title=title or f"Wealth relative to {benchmark}",
            ylabel="Relative wealth (%)",
            ncols=ncols,
            zero_line=True,
            path=path,
        )

    def plot_drawdowns(
        self,
        models: Sequence[str] | None = None,
        start: Date = None,
        end: Date = None,
        path: Path | str | None = None,
    ):
        """Drawdown paths (%) of the selected models."""
        dd = self.drawdown_table(start, end, models)
        return plot_lines(
            {c: dd[c] for c in dd},
            title="Drawdown",
            ylabel="Drawdown (%)",
            colors=self._colors(list(dd.columns)),
            path=path,
        )

    def plot_metric(
        self,
        metric: str,
        models: Sequence[str] | None = None,
        start: Date = None,
        end: Date = None,
        title: str | None = None,
        path: Path | str | None = None,
    ):
        """Bar chart of one summary metric across models (title states the period)."""
        values = self.summary_table(start, end, [metric], models).loc[metric]
        if title is None:
            first = min(self._models[n].timeseries.index[0] for n in values.index)
            last = max(self._models[n].timeseries.index[-1] for n in values.index)
            lo = max(first, pd.Timestamp(start)) if start is not None else first
            hi = min(last, pd.Timestamp(end)) if end is not None else last
            title = f"{metric}, {lo:%Y-%m} to {hi:%Y-%m}"
        return plot_bars(values, title=title, xlabel=metric, path=path)

    def plot_rebalance_metric(
        self,
        column: str,
        models: Sequence[str] | None = None,
        ylabel: str = "",
        path: Path | str | None = None,
    ):
        """Per-rebalance quantity over time (e.g. turnover, ex-post CV, iterations)."""
        table = self.rebalance_table(column, models)
        return plot_lines(
            {c: table[c] for c in table},
            title=column,
            ylabel=ylabel or column,
            colors=self._colors(list(table.columns)),
            markers=True,
            path=path,
        )

    def plot_weights(self, model: str, path: Path | str | None = None):
        """Heatmap of a model's target weights (assets x rebalance dates)."""
        weights = self._models[model].weights.T
        return plot_heatmap(
            weights, title=f"Portfolio weights: {model}", colorbar_label="Weight", path=path
        )
