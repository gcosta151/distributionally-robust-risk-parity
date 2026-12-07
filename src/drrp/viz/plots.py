"""Static research figures (matplotlib), built from pandas objects.

Style rules: a validated categorical palette assigned in fixed order (colors follow
the entity, never cycled; at most 8 series per axes), 2px lines, a recessive grid, a
single y-axis, a legend for >= 2 series plus de-collided direct end labels so identity
never relies on color alone, and a single-hue sequential ramp for magnitudes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

SERIES_COLORS = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#6250d6",  # violet
    "#e34948",  # red
)
SEQUENTIAL_BLUES = (
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
    "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b",
)  # fmt: skip
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#1a1a19"
TEXT_SECONDARY = "#52514e"
GRID = "#e1e0d9"
MAX_SERIES = len(SERIES_COLORS)


def color_map(names: Sequence[str]) -> dict[str, str]:
    """Assign categorical colors to names in fixed order.

    Args:
        names: Series names in display order (at most 8).

    Returns:
        Mapping name -> hex color.

    Raises:
        ValueError: If there are more than 8 names (use subsets or small multiples).
    """
    names = list(names)
    if len(names) > MAX_SERIES:
        raise ValueError(
            f"{len(names)} series exceed the {MAX_SERIES}-color palette; select a subset "
            "or use small multiples."
        )
    return dict(zip(names, SERIES_COLORS, strict=False))


def style_axes(ax) -> None:
    """Apply the recessive grid/axes style."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.grid(False, axis="x")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)


def _x_numeric(ax, x) -> float:
    """Convert an x value (timestamp or number) to axis data coordinates."""
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        import matplotlib.dates as mdates

        return float(mdates.date2num(pd.Timestamp(x).to_pydatetime()))
    return float(x)


def direct_labels(ax, series: Mapping[str, pd.Series], min_gap_px: float = 13.0) -> None:
    """Label each line at its last point, nudging labels apart to avoid overlap.

    Call after the axis scale and limits are final.
    """
    ax.figure.canvas.draw()
    to_display, to_data = ax.transData, ax.transData.inverted()
    ends = []
    for name, values in series.items():
        values = values.dropna()
        if values.empty:
            continue
        x_disp, y_disp = to_display.transform((_x_numeric(ax, values.index[-1]), values.iloc[-1]))
        ends.append([y_disp, x_disp, name])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < min_gap_px:
            ends[i][0] = ends[i - 1][0] + min_gap_px
    for y_disp, x_disp, name in ends:
        x_data, y_data = to_data.transform((x_disp + 6.0, y_disp))
        ax.text(x_data, y_data, name, va="center", ha="left", fontsize=8, color=TEXT_PRIMARY)


def save_figure(fig, path: Path | str | None) -> None:
    """Save a figure if a path is given (format from the extension)."""
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")


def plot_lines(
    series: Mapping[str, pd.Series],
    title: str = "",
    ylabel: str = "",
    colors: Mapping[str, str] | None = None,
    log_scale: bool = False,
    zero_line: bool = False,
    markers: bool = False,
    path: Path | str | None = None,
    figsize: tuple[float, float] = (9.0, 4.8),
):
    """Plot several series on one axis with legend and direct end labels.

    Args:
        series: Mapping name -> Series (shared x type).
        title: Figure title.
        ylabel: Y-axis label (units).
        colors: Name -> color; defaults to color_map(list(series)).
        log_scale: Logarithmic y-axis.
        zero_line: Draw a reference line at y = 0.
        markers: Draw markers (for sparse series such as per-rebalance values).
        path: Optional output path.
        figsize: Figure size in inches.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    colors = dict(colors) if colors is not None else color_map(list(series))
    fig, ax = plt.subplots(figsize=figsize, facecolor=SURFACE)
    style_axes(ax)
    if zero_line:
        ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    for name, values in series.items():
        ax.plot(
            values.index,
            values.to_numpy(),
            color=colors[name],
            linewidth=2.0,
            label=name,
            marker="o" if markers else None,
            markersize=4 if markers else None,
        )
    if log_scale:
        ax.set_yscale("log")
    if len(series) >= 2:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_PRIMARY, loc="best")
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    direct_labels(ax, series)
    save_figure(fig, path)
    return fig


def plot_small_multiples(
    panels: Mapping[str, Mapping[str, pd.Series]],
    title: str = "",
    ylabel: str = "",
    ncols: int = 3,
    zero_line: bool = False,
    sharey: bool = True,
    path: Path | str | None = None,
):
    """One panel per group; within each panel colors are assigned by position.

    Use this when the same ordered set of variants (e.g. omega = 0.15, 0.30, 0.45) is
    shown in several groups (e.g. one panel per divergence), so position-color
    correspondence carries the shared meaning across panels.

    Args:
        panels: Mapping panel title -> mapping series name -> Series (<= 8 each).
        title: Overall title.
        ylabel: Y-axis label.
        ncols: Panels per row.
        zero_line: Reference line at y = 0 in each panel.
        sharey: Share the y-axis across panels.
        path: Optional output path.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    n = len(panels)
    if n == 0:
        raise ValueError("No panels to plot.")
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.6 * ncols, 3.4 * nrows),
        sharey=sharey,
        squeeze=False,
        facecolor=SURFACE,
    )
    for ax, (panel, series) in zip(axes.flat, panels.items(), strict=False):
        style_axes(ax)
        if zero_line:
            ax.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
        colors = color_map(list(series))
        for name, values in series.items():
            ax.plot(values.index, values.to_numpy(), color=colors[name], linewidth=1.6, label=name)
        ax.set_title(panel, loc="left", fontsize=10, color=TEXT_PRIMARY)
        if len(series) >= 2:
            ax.legend(frameon=False, fontsize=7, labelcolor=TEXT_PRIMARY, loc="best")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    save_figure(fig, path)
    return fig


def plot_bars(
    values: pd.Series,
    title: str = "",
    xlabel: str = "",
    value_format: str = "{:.3f}",
    path: Path | str | None = None,
):
    """Horizontal bar chart of one measure across categories (single hue, labeled).

    Args:
        values: Values indexed by category (plotted top to bottom in index order).
        title: Figure title.
        xlabel: Axis label (units).
        value_format: Format for the value labels at the bar ends.
        path: Optional output path.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 0.45 * len(values) + 1.2), facecolor=SURFACE)
    style_axes(ax)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    positions = np.arange(len(values))[::-1]
    ax.barh(positions, values.to_numpy(), height=0.55, color=SERIES_COLORS[0])
    ax.set_yticks(positions, [str(i) for i in values.index])
    span = float(np.nanmax(np.abs(values.to_numpy()))) or 1.0
    for y, v in zip(positions, values.to_numpy(), strict=False):
        offset = 0.01 * span * (1 if v >= 0 else -1)
        ax.text(
            v + offset,
            y,
            value_format.format(v),
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    ax.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=9)
    fig.tight_layout()
    save_figure(fig, path)
    return fig


def plot_heatmap(
    frame: pd.DataFrame,
    title: str = "",
    colorbar_label: str = "",
    path: Path | str | None = None,
):
    """Heatmap of a non-negative magnitude (rows x columns) with a sequential blue ramp.

    Args:
        frame: Values to plot (e.g. assets x rebalance dates).
        title: Figure title.
        colorbar_label: Label of the color bar.
        path: Optional output path.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("drrp_blues", SEQUENTIAL_BLUES)
    fig, ax = plt.subplots(figsize=(10.0, 0.22 * frame.shape[0] + 1.8), facecolor=SURFACE)
    image = ax.imshow(frame.to_numpy(), aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_yticks(
        range(frame.shape[0]), [str(r) for r in frame.index], fontsize=7, color=TEXT_SECONDARY
    )
    step = max(1, frame.shape[1] // 12)
    ticks = list(range(0, frame.shape[1], step))
    labels = [
        c.strftime("%Y-%m") if isinstance(c, pd.Timestamp) else str(c) for c in frame.columns[ticks]
    ]
    ax.set_xticks(ticks, labels, fontsize=7, color=TEXT_SECONDARY, rotation=45, ha="right")
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    bar.set_label(colorbar_label, color=TEXT_SECONDARY, fontsize=8)
    bar.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY)
    fig.tight_layout()
    save_figure(fig, path)
    return fig
