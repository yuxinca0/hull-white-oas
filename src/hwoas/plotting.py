"""Shared figure style for the project.

Model curve: dark blue solid. Benchmark or alternative: light gray dashed.
Knots and problems: red.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.figure import Figure

COLORS = {
    "model": "#1f4e9c",
    "benchmark": "#9ca3af",
    "benchmark_text": "#6b7280",
    "red": "#c0392b",
    "note": "#1a1a1a",
    "muted": "#555555",
    "shade": "#eeeeee",
    "guide": "#808080",
    "region_linear": "#e3eefc",
    "region_spline": "#fdf4d7",
}

MODEL = dict(color=COLORS["model"], lw=1.8)
BENCHMARK = dict(color=COLORS["benchmark"], lw=1.4, ls="--")
KNOT = dict(ls="none", marker="o", ms=4, color=COLORS["red"], zorder=5)
NOTE = dict(fontsize=9, color=COLORS["note"], va="center",
            arrowprops=dict(arrowstyle="->", color=COLORS["note"], lw=0.9))

RC = {
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}


@contextmanager
def figure(**kwargs: Any) -> Iterator[Figure]:
    """Create a figure in the project style; settings apply only inside the block."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context(RC):
        fig = plt.figure(**kwargs)
        try:
            yield fig
        finally:
            plt.close(fig)


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
