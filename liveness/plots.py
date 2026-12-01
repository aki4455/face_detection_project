"""Face-free figures for the report (training curves, comparisons). Saved as PNG.

Style: one y-axis per panel, 2 px lines, series colours in a fixed order (blue, orange,
aqua, yellow, magenta), a legend plus direct labels at the line ends, text in neutral greys.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
# sequential blue ramp (steps 100 -> 700), light = near zero
BLUE_RAMP = ("#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
             "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e")


def _style(ax, title: str, xlabel: str, ylabel: str | None = None) -> None:
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=TEXT2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _end_labels(ax, ends: list[tuple[float, float, str]]) -> None:
    """Direct labels right of the line ends, pushed apart vertically when the ends are close."""
    lo, hi = ax.get_ylim()
    min_gap = 0.07 * (hi - lo)
    last = None
    for x, y, text in sorted(ends, key=lambda e: e[1]):
        ly = y if last is None else max(y, last + min_gap)
        last = ly
        ax.annotate(text, (x, ly), xytext=(8, 0), textcoords="offset points", va="center",
                    color=TEXT2, fontsize=8, annotation_clip=False)


def _unfreeze_line(ax, x: float | None, values_at_x: list[float]) -> None:
    """Dashed line where phase 2 starts; its label goes to the side (top/bottom) the lines leave free."""
    if x is None:
        return
    ax.axvline(x, color=TEXT2, linewidth=1, linestyle="--")
    lo, hi = ax.get_ylim()
    top = np.mean(values_at_x) < (lo + hi) / 2
    ax.annotate("unfreeze", (x, 1 if top else 0), xycoords=("data", "axes fraction"),
                xytext=(4, -4 if top else 4), textcoords="offset points", va="top" if top else "bottom",
                color=TEXT2, fontsize=8)


def _best_marker(ax, x: float, y: float, color: str) -> None:
    ax.plot([x], [y], "o", markersize=8, color=color, markeredgecolor="white", markeredgewidth=2, zorder=5)
    lo, hi = ax.get_ylim()
    above = y < (lo + hi) / 2
    ax.annotate("best", (x, y), xytext=(0, 9 if above else -10), textcoords="offset points", ha="center",
                va="bottom" if above else "top", color=TEXT2, fontsize=8)


def _epoch_axis(ax, last_epoch: int, label_room: float) -> None:
    step = max(1, last_epoch // 10)
    ax.set_xticks(range(1, last_epoch + 1, step))
    ax.set_xlim(0.7, last_epoch + label_room)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def training_curves(history: pd.DataFrame, path: Path, best_epoch: int | None = None,
                    unfreeze_at: float | None = None, title: str = "") -> Path:
    """Loss and balanced accuracy per epoch, training vs validation people."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    panels = [("loss", "Loss (lower is better)", "binary cross-entropy"),
              ("bacc", "Balanced accuracy at threshold 0.5", "(real acc. + fake acc.) / 2")]
    series = (("train", "train"), ("val", "validation"))
    x = history["epoch"].to_numpy()
    for ax, (key, panel_title, ylabel) in zip(axes, panels):
        for i, (split, label) in enumerate(series):
            ax.plot(x, history[f"{split}_{key}"], color=SERIES[i], linewidth=2, label=label)
        _style(ax, panel_title, "epoch", ylabel)
        _epoch_axis(ax, int(x.max()), label_room=1.6)
        _end_labels(ax, [(x[-1], float(history[f"{s}_{key}"].iloc[-1]), lab) for s, lab in series])
        if unfreeze_at is not None:
            _unfreeze_line(ax, unfreeze_at, [float(np.interp(unfreeze_at, x, history[f"{s}_{key}"])) for s, _ in series])
        if best_epoch is not None and best_epoch in set(x):
            _best_marker(ax, best_epoch, float(history.loc[history["epoch"] == best_epoch, f"val_{key}"].iloc[0]),
                         SERIES[1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, path)


def comparison_curves(histories: dict[str, pd.DataFrame], path: Path, unfreeze_at: float | None = None,
                      title: str = "") -> Path:
    """Validation loss per epoch, one line per freeze policy."""
    fig, ax = plt.subplots(figsize=(7.5, 4), dpi=150)
    for i, (label, h) in enumerate(histories.items()):
        ax.plot(h["epoch"], h["val_loss"], color=SERIES[i % len(SERIES)], linewidth=2, label=label)
    _style(ax, title or "Validation loss by freeze policy (lower is better)", "epoch", "balanced cross-entropy")
    last = int(max(h["epoch"].max() for h in histories.values()))
    longest = max(len(label) for label in histories)
    _epoch_axis(ax, last, label_room=0.5 + 0.11 * longest * max(last, 4) / 4)
    _end_labels(ax, [(float(h["epoch"].iloc[-1]), float(h["val_loss"].iloc[-1]), label)
                     for label, h in histories.items()])
    if unfreeze_at is not None:
        _unfreeze_line(ax, unfreeze_at, [float(np.interp(unfreeze_at, h["epoch"], h["val_loss"]))
                                         for h in histories.values()])
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    return _save(fig, path)


def confusion_matrix(counts: pd.DataFrame, path: Path, title: str = "") -> Path:
    """Rows = what was in front of the camera (real, print, ...), columns = the decision.

    Cell colour = share of the row (sequential blue), cell text = count and share.
    """
    shares = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(5.2, 0.62 * len(counts) + 1.5), dpi=150)
    ax.imshow(shares.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    # 2 px white gaps between the cells
    for i in range(len(counts) + 1):
        ax.axhline(i - 0.5, color="white", linewidth=2)
    for j in range(counts.shape[1] + 1):
        ax.axvline(j - 0.5, color="white", linewidth=2)
    for i in range(len(counts)):
        for j in range(counts.shape[1]):
            s = shares.iat[i, j]
            ax.text(j, i, f"{int(counts.iat[i, j])}\n{s:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if s >= 0.45 else TEXT)
    ax.set_xticks(range(counts.shape[1]), counts.columns)
    ax.set_yticks(range(len(counts)), counts.index)
    ax.tick_params(length=0, colors=TEXT2, labelsize=9)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_ylabel("in front of the camera", color=TEXT2, fontsize=9)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, loc="left", pad=28)
    fig.tight_layout()
    return _save(fig, path)


def error_curves(panels: dict[str, pd.DataFrame], threshold: float, path: Path, title: str = "") -> Path:
    """APCER and BPCER against the decision threshold, one panel per group (val, test).

    Each DataFrame has columns threshold, apcer, bpcer. The chosen threshold is marked.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), dpi=150, squeeze=False)
    series = (("apcer", "fakes accepted (APCER)"), ("bpcer", "real rejected (BPCER)"))
    for ax, (name, df) in zip(axes[0], panels.items()):
        for i, (key, label) in enumerate(series):
            ax.plot(df["threshold"], df[key], color=SERIES[i], linewidth=2, label=label)
        _style(ax, name, "threshold (accept as REAL when score >= threshold)", "error rate")
        ax.set_xlim(0, 1.18)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        _end_labels(ax, [(1.0, float(df[key].iloc[-1]), label.split(" (")[1].rstrip(")")) for key, label in series])
        ax.axvline(threshold, color=TEXT2, linewidth=1, linestyle="--")
        ax.annotate(f"chosen {threshold:.2f}", (threshold, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -4), textcoords="offset points", va="top", color=TEXT2, fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, path)
