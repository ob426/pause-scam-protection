"""One consistent, uncluttered figure style for every chart in the project."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEAL = "#0F766E"        # sequence model / AI output (as in my design figures)
TEAL_LIGHT = "#7CC6BC"
SLATE = "#64748B"       # per-transaction baseline
ORANGE = "#C2410C"      # thresholds, rules and human decisions
INK = "#1F2937"
GRID = "#E5E7EB"

MODEL_COLOURS = {
    "per_transaction_gbm": SLATE,
    "sequence_logistic": TEAL_LIGHT,
    "sequence_gbm": TEAL,
}
MODEL_LABELS = {
    "per_transaction_gbm": "Per-transaction (gradient boosting)",
    "sequence_logistic": "Sequence features (logistic regression)",
    "sequence_gbm": "Sequence features (gradient boosting)",
}

FOOTNOTE = "Synthetic, illustrative data. Not real customers or payments."


def apply_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (7.2, 4.4),
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9CA3AF",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def finish(fig, path, subtitle: str | None = None) -> None:
    """Add the subtitle and synthetic-data footnote, then save."""
    if subtitle:
        fig.axes[0].text(0, 1.02, subtitle, transform=fig.axes[0].transAxes, fontsize=9, color=SLATE, va="bottom")
    fig.text(0.01, 0.01, FOOTNOTE, fontsize=8, color=SLATE, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
