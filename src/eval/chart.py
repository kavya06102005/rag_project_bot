"""Draw a comparison chart of the strategies."""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Draw to files only; no window needed.
import matplotlib.pyplot as plt  # noqa: E402

from src.eval.metrics import StrategyScores  # noqa: E402

BAR = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def save_chart(
    scores: Sequence[StrategyScores], cutoffs: Sequence[int], title: str, path: Path
) -> None:
    """Save one panel per metric, with 95% intervals on the hit rates.

    Every metric gets its own panel and shared strategy order, so bars are
    compared within a metric and nothing depends on telling colours apart.
    """
    panels: list[tuple[str, list[float], list[tuple[float, float]] | None]] = [
        (
            f"Hit@{cutoff}",
            [s.hit_rate(cutoff) for s in scores],
            [s.hit_interval(cutoff) for s in scores],
        )
        for cutoff in cutoffs
    ]
    panels.append(("MRR", [s.mrr for s in scores], None))
    panels.append(("Evidence coverage", [s.coverage for s in scores], None))

    names = [s.strategy for s in scores]
    rows = range(len(names))
    figure, axes = plt.subplots(
        1, len(panels), figsize=(2.6 * len(panels) + 1.2, 0.45 * len(names) + 1.6), sharey=True
    )
    for axis, (label, values, intervals) in zip(axes, panels, strict=True):
        axis.barh(rows, values, height=0.55, color=BAR)
        label_x = values
        if intervals:
            lower = [value - low for value, (low, _) in zip(values, intervals, strict=True)]
            upper = [high - value for value, (_, high) in zip(values, intervals, strict=True)]
            axis.errorbar(
                values, rows, xerr=[lower, upper], fmt="none", ecolor=MUTED, elinewidth=1, capsize=3
            )
            label_x = [high for _, high in intervals]
        for row, (value, x) in enumerate(zip(values, label_x, strict=True)):
            axis.text(
                x + 0.03,
                row,
                f"{value:.0%}" if intervals else f"{value:.2f}",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        axis.set_title(label, fontsize=10, color=TEXT, loc="left")
        axis.set_xlim(0, 1.3)
        axis.set_xticks([0, 0.5, 1])
        axis.set_xticklabels(["0", "0.5", "1"] if not intervals else ["0%", "50%", "100%"])
        axis.tick_params(colors=MUTED, labelsize=8, length=0)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(list(rows), names, color=TEXT, fontsize=9)
    axes[0].invert_yaxis()
    figure.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    figure.text(0.01, 0.01, "Whiskers: 95% confidence interval", fontsize=7, color=MUTED)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=200, facecolor="white")
    plt.close(figure)
