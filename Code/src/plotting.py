"""
Common figure settings and save_fig.

LLM-assisted
------------
Tool: Claude Opus 5.5 (Anthropic, November–December 2026)
Level: 1 - Debugging
Role: Our own code from project 2 (figure settings and save_fig). Claude made the column figures narrower so
the fonts keep their size in the report.
"""

from pathlib import Path
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
COLUMN = (3.2, 2.4)  # plus the 0.1 in white margin on each side: about 3.4 in, the column width  
PAGE = (7.0, 2.6)   

plt.rcParams.update({
    "figure.figsize": COLUMN,
    "figure.constrained_layout.use": True,
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "lines.linewidth": 1.2, "lines.markersize": 3.5,
    "savefig.bbox": "tight",
})


def save_fig(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    plt.close(fig)