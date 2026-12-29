"""The charts used in the notebook. Each function draws one figure and returns it."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE_TO_RED = LinearSegmentedColormap.from_list("blue_red", [BLUE, "#efefef", "#ec4647"])


def _axes(title, n=1, size=(10, 3.8)):
    figure, axes = plt.subplots(1, n, figsize=size, layout="constrained", facecolor="white")
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, length=0)
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    return figure, axes


def plot_history(sales: pd.Series, title="Daily sales"):
    figure, ax = _axes(title)
    ax.plot(sales.index, sales, color="#9dc8f7", linewidth=0.8, label="each day")
    ax.plot(sales.rolling(28, center=True).mean(), color=BLUE, linewidth=2, label="28-day average")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper left", ncols=2)
    return figure


def plot_patterns(sales: pd.Series, title="Average sales by weekday and by month"):
    figure, axes = _axes(title, n=2)
    groups = [
        (sales.groupby(sales.index.dayofweek).mean(), "Mon Tue Wed Thu Fri Sat Sun".split()),
        (sales.groupby(sales.index.month).mean(), "J F M A M J J A S O N D".split()),
    ]
    for ax, (means, names) in zip(axes, groups):
        first = 0 if len(names) == 7 else 1
        ax.bar(means.index - first, means, width=0.55, color=BLUE)
        ax.set_xticks(range(len(names)), names)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return figure


def plot_memory(memory: np.ndarray, weekdays, title="The memory, day by day"):
    """`memory` has one row per day and one column per memory cell."""
    figure, ax = _axes(title, size=(10, 4))
    ax.grid(False)
    image = ax.imshow(memory.T, aspect="auto", cmap=BLUE_TO_RED, vmin=-1, vmax=1,
                      interpolation="nearest")
    ax.set_xticks(range(len(weekdays)), weekdays)
    ax.set_xlabel("day being read, oldest to newest", color=MUTED)
    ax.set_ylabel("memory cell", color=MUTED)
    figure.colorbar(image, ax=ax, shrink=0.8, label="value").outline.set_visible(False)
    return figure


def plot_training(history: pd.DataFrame, title="Error after each pass over the data"):
    figure, ax = _axes(title)
    ax.plot(history["epoch"], history["train"], color=BLUE, linewidth=2, label="training period")
    ax.plot(history["epoch"], history["validation"], color=ORANGE, linewidth=2,
            label="validation period (never trained on)")
    best = history.loc[history["validation"].idxmin()]
    ax.scatter(best["epoch"], best["validation"], s=70, color=ORANGE, edgecolor="white",
               linewidth=2, zorder=3)
    ax.annotate("kept this version", (best["epoch"], best["validation"]), color=INK,
                xytext=(0, 14), textcoords="offset points", ha="center")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("epoch", color=MUTED)
    ax.legend(frameon=False, labelcolor=MUTED)
    return figure


def plot_comparison(errors: dict[str, float], title="Average error on the test period (lower is better)"):
    names = sorted(errors, key=errors.get, reverse=True)
    figure, ax = _axes(title, size=(10, 0.6 * len(names) + 1))
    colors = [MUTED if "week" in name.lower() else BLUE for name in names]
    bars = ax.barh(names, [errors[n] for n in names], height=0.5, color=colors)
    ax.bar_label(bars, fmt="%.1f%%", padding=6, color=INK)
    ax.grid(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", labelcolor=INK)
    return figure


def plot_reach(before: np.ndarray, after: np.ndarray,
               title="How much each past day affects the forecast"):
    """One value per past day, oldest first, before and after training."""
    figure, ax = _axes(title)
    days_ago = np.arange(len(before), 0, -1)
    for values, color, name in [(before, ORANGE, "before training"), (after, BLUE, "after training")]:
        ax.plot(days_ago, 100 * values / values.sum(), color=color, linewidth=2, label=name)
    ax.invert_xaxis()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("days ago", color=MUTED)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax.legend(frameon=False, labelcolor=MUTED, loc="upper left")
    return figure


def plot_forecast(sales: pd.Series, forecast: pd.Series, actual: pd.Series | None = None,
                  title="Forecast", days_shown=56):
    """Recent sales, then the forecast. Pass `actual` to see how a past forecast turned out."""
    recent = sales.iloc[-days_shown:]
    figure, ax = _axes(title)
    ax.plot(recent.index, recent, color=BLUE, linewidth=2, label="actual sales")
    if actual is not None:
        joined = pd.concat([recent.iloc[-1:], actual])
        ax.plot(joined.index, joined, color=BLUE, linewidth=2)
    joined = pd.concat([recent.iloc[-1:], forecast])
    ax.plot(joined.index, joined, color=ORANGE, linewidth=2, label="forecast")
    ax.axvline(recent.index[-1], color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    ax.annotate("forecast made here", (recent.index[-1], 1), xycoords=("data", "axes fraction"),
                xytext=(-6, -4), textcoords="offset points", ha="right", va="top", color=MUTED)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(frameon=False, labelcolor=MUTED, loc="lower left", ncols=2)
    return figure
