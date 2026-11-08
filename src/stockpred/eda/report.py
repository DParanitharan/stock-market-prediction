"""Shared figure style, a few chart forms, and saving figures and tables into reports/."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from stockpred.utils.paths import REPO_DIR

FIGURES = REPO_DIR / "reports" / "figures"
TABLES = REPO_DIR / "reports" / "tables"
# Colour-blind-checked categorical order; slots 3-4 sit below 3:1 contrast, so every chart has a
# legend and its numbers are also saved as a table.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"
DIVERGING = LinearSegmentedColormap.from_list("diverging", [SERIES[0], "#f0efec", SERIES[1]])

mpl.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "lines.linewidth": 1.5,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": False,
    }
)


def save_figure(figure: Figure, name: str, folder: Path = FIGURES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    return path


def save_table(table: pd.DataFrame | pd.Series, name: str, folder: Path = TABLES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
    table.to_csv(path, float_format="%.6g")
    return path


def _axes(title: str, xlabel: str, ylabel: str) -> tuple[Figure, Axes]:
    figure, ax = plt.subplots(figsize=(7, 4))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return figure, ax


def lines(
    frame: pd.DataFrame, title: str, xlabel: str, ylabel: str, reference: float | None = None
) -> Figure:
    """One line per column (at most four), markers at each point."""
    figure, ax = _axes(title, xlabel, ylabel)
    for column in frame.columns:
        ax.plot(frame.index, frame[column], marker="o", markersize=4, label=str(column))
    if reference is not None:
        ax.axhline(reference, color=MUTED, linewidth=1, linestyle="--")
    if frame.shape[1] > 1:
        ax.legend()
    return figure


def histogram(
    values: pd.Series,
    title: str,
    xlabel: str,
    bins: int | Sequence[float] = 60,
    log_x: bool = False,
    marks: Sequence[float] = (),
) -> Figure:
    figure, ax = _axes(title, xlabel, "count")
    x = values.dropna()
    if log_x:
        x = x[x > 0]
        ax.set_xscale("log")
    edges = list(np.geomspace(x.min(), x.max(), 60)) if log_x else bins
    ax.hist(x, bins=edges, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
    for mark in marks:
        ax.axvline(mark, color=MUTED, linewidth=1, linestyle="--")
    return figure


def qq(points: pd.DataFrame, title: str) -> Figure:
    figure, ax = _axes(title, "standard normal quantile", "sample robust z-score")
    ax.plot(points["normal"], points["sample"], "o", markersize=3, label="returns")
    limit = float(points["normal"].abs().max())
    ax.plot([-limit, limit], [-limit, limit], color=MUTED, linewidth=1, label="normal")
    ax.legend()
    return figure


def heatmaps(frames: dict[str, pd.DataFrame], title: str) -> Figure:
    """Side-by-side correlation matrices on one diverging scale from -1 to 1."""
    figure, axes = plt.subplots(1, len(frames), figsize=(6 * len(frames), 5), layout="constrained")
    for ax, (name, corr) in zip(np.atleast_1d(axes), frames.items(), strict=True):
        image = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
        ax.set(title=name, xticks=range(len(corr)), yticks=range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr.index)
        ax.grid(False)
        for (i, j), value in np.ndenumerate(corr.to_numpy()):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    figure.colorbar(image, ax=axes, shrink=0.8, label="correlation")
    figure.suptitle(title, fontweight="bold")
    return figure


def grouped_bars(frame: pd.DataFrame, title: str, xlabel: str, ylabel: str) -> Figure:
    """Bars per index value, one colour per column (at most four)."""
    figure, ax = _axes(title, xlabel, ylabel)
    width = 0.8 / frame.shape[1]
    x = np.arange(len(frame))
    for i, column in enumerate(frame.columns):
        ax.bar(x + i * width, frame[column], width * 0.92, label=str(column))
    ax.set_xticks(x + width * (frame.shape[1] - 1) / 2, [str(i) for i in frame.index])
    if frame.shape[1] > 1:
        ax.legend()
    return figure


def over_time(
    frame: pd.DataFrame, title: str, ylabel: str, steps: pd.DataFrame | None = None
) -> Figure:
    """Daily series; `steps` draws a dashed segment per row (start, end, value)."""
    figure, ax = _axes(title, "date", ylabel)
    for column in frame.columns:
        ax.plot(frame.index, frame[column], linewidth=0.8, label=str(column))
    if steps is not None:
        ax.hlines(
            steps["value"].to_numpy(float),
            steps["start"].to_numpy(),
            steps["end"].to_numpy(),
            color=INK,
            linestyle="--",
            linewidth=1,
            label="cut-off (training median)",
        )
    if frame.shape[1] > 1 or steps is not None:
        ax.legend()
    return figure
