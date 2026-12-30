"""Simple charts with one shared style.

In a notebook the chart appears under the cell. In a script it is saved in `output/`.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

COLORS = ["#257de0", "#f47230", "#00b894"]  # blue, orange, green: safe for colour-blind readers
INK, MUTED, GRID, PALE = "#191919", "#666666", "#e6e6e6", "#cfcfcf"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f9ff", "#84b9f3", "#0e3d7e"])
BLUE_RED = LinearSegmentedColormap.from_list("blue_red", ["#257de0", "#efefef", "#ec4647"])


def _number(value, _=None):
    if abs(value) >= 1e6:
        return f"{value / 1e6:g}M"
    if abs(value) >= 1e4:
        return f"{value / 1e3:g}K"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:g}"


def _start(title, size):
    figure, ax = plt.subplots(figsize=size, layout="constrained", facecolor="white")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    return figure, ax


def _finish(figure, title):
    try:
        get_ipython  # noqa: F821  (only exists inside a notebook)
        plt.show()
    except NameError:
        folder = Path("output")
        folder.mkdir(exist_ok=True)
        path = folder / (re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60] + ".png")
        figure.savefig(path, dpi=130)
        print(f"Chart saved: {path}")
    plt.close(figure)


def _legend(ax, count):
    if count > 1:
        ax.legend(frameon=False, labelcolor=MUTED, loc="best")


def bars(values, title, unit="", highlight=None, decimals=0):
    """Horizontal bars, biggest first. `highlight` colours only the named bars blue."""
    values = pd.Series(values).sort_values()
    figure, ax = _start(title, (9, 0.42 * len(values) + 1.1))
    chosen = set(values.index if highlight is None else np.atleast_1d(highlight))
    colors = [COLORS[0] if name in chosen else PALE for name in values.index]
    drawn = ax.barh([str(name) for name in values.index], values, height=0.6, color=colors)
    ax.bar_label(drawn, labels=[f"{v:,.{decimals}f}{unit}" for v in values], padding=5, color=INK)
    ax.set_xticks([])
    ax.margins(x=0.12)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)
    _finish(figure, title)


def weights(values, title, decimals=0):
    """Bars to the right push up (red), bars to the left push down (blue)."""
    values = pd.Series(values).sort_values()
    figure, ax = _start(title, (9, 0.42 * len(values) + 1.1))
    colors = ["#ec4647" if v > 0 else COLORS[0] for v in values]
    drawn = ax.barh([str(name) for name in values.index], values, height=0.6, color=colors)
    ax.bar_label(drawn, labels=[f"{v:+,.{decimals}f}" for v in values], padding=5, color=INK)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xticks([])
    ax.margins(x=0.15)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)
    _finish(figure, title)


def lines(series, title, x="", y="", zero=False, log_x=False):
    """One line per entry of `series`, a dict of name -> pandas Series (up to three)."""
    figure, ax = _start(title, (10, 3.8))
    for (name, values), color in zip(series.items(), COLORS, strict=False):
        values = pd.Series(values)
        ax.plot(values.index, values, color=color, linewidth=2, label=name,
                marker="o" if len(values) <= 40 else None, markersize=4)
    ax.grid(axis="y", color=GRID)
    ax.yaxis.set_major_formatter(FuncFormatter(_number))
    if zero:
        ax.set_ylim(bottom=0)
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x, color=MUTED)
    ax.set_ylabel(y, color=MUTED)
    _legend(ax, len(series))
    _finish(figure, title)


def dots(x, y, title, x_label, y_label, group=None, size=14, log=False, names=None, line=False):
    """A scatter chart. `group` may hold up to three groups; the rest is drawn in grey."""
    figure, ax = _start(title, (9, 5))
    x, y = np.asarray(x, float), np.asarray(y, float)
    if group is None:
        ax.scatter(x, y, s=size, color=COLORS[0], alpha=0.6, linewidth=0)
    else:
        group = pd.Series(np.asarray(group)).astype("string").fillna("other")
        top = [g for g in group.value_counts().index if g != "other"]
        if group.nunique() <= 3 and "other" not in set(group):
            top = sorted(top)
        else:
            top = top[:3]
            rest = ~group.isin(top)
            ax.scatter(x[rest], y[rest], s=size, color=PALE, alpha=0.6, linewidth=0, label="other")
        for name, color in zip(top, COLORS):
            here = (group == name).to_numpy(bool)
            ax.scatter(x[here], y[here], s=size, color=color, alpha=0.7, linewidth=0, label=name)
        legend = ax.legend(frameon=False, labelcolor=MUTED)
        for handle in legend.legend_handles:
            handle.set_sizes([50])
            handle.set_alpha(1)
    if line:
        ends = [max(np.nanmin(x), np.nanmin(y)), min(np.nanmax(x), np.nanmax(y))]
        ax.plot(ends, ends, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    if names is not None:
        for px, py, name in zip(x, y, names):
            if name:
                ax.annotate(name, (px, py), xytext=(5, 3), textcoords="offset points", fontsize=9,
                            color=INK)
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(_number))
    ax.grid(color=GRID)
    ax.set_xlabel(x_label, color=MUTED)
    ax.set_ylabel(y_label, color=MUTED)
    _finish(figure, title)


def heat(table: pd.DataFrame, title, x="", y="", decimals=0, diverging=False, numbers=True):
    """A coloured table. `diverging` uses blue below zero and red above zero."""
    figure, ax = _start(title, (max(6, 0.85 * table.shape[1] + 2.5), 0.45 * table.shape[0] + 1.4))
    values = table.to_numpy(float)
    limit = np.nanmax(np.abs(values))
    low, high = (-limit, limit) if diverging else (np.nanmin(values), np.nanmax(values))
    ax.imshow(values, aspect="auto", cmap=BLUE_RED if diverging else BLUES, vmin=low, vmax=high)
    ax.set_xticks(range(table.shape[1]), [str(c) for c in table.columns],
                  rotation=30 if max(len(str(c)) for c in table.columns) > 9 else 0,
                  ha="right" if max(len(str(c)) for c in table.columns) > 9 else "center")
    ax.set_yticks(range(table.shape[0]), [str(i) for i in table.index])
    if numbers:
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            if np.isfinite(value):
                dark = abs(value) > 0.75 * limit if diverging else (value - low) > 0.6 * (high - low)
                ax.text(column, row, f"{value:,.{decimals}f}", ha="center", va="center", fontsize=9,
                        color="white" if dark else INK)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel(x, color=MUTED)
    ax.set_ylabel(y, color=MUTED)
    _finish(figure, title)
