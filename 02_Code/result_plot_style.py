"""Compact comparison panels using the supplied systems-paper visual reference."""

from project_paths import project_path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = project_path("paper_figures_tables")
BLUE = "#1686ef"
GREEN = "#60bfa2"
RED = "#f23b30"
CYAN = "#00bfc4"
ORANGE = "#ff9800"


def style_axis(ax):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(.65)
    ax.set_axisbelow(True)
    ax.grid(True, color="#bdbdbd", linewidth=.45, alpha=.85)
    ax.tick_params(direction="in", length=2.5, width=.6, labelsize=7)


def save(fig, filename):
    fig.savefig(OUT / f"{filename}.pdf")
    fig.savefig(OUT / f"{filename}.png", dpi=220)
    plt.close(fig)


def draw_holdout(result):
    # Use the expanded locked-result figure for manuscript Figure 3.
    from plot_locked_holdout import draw
    draw(result)


def draw_policy(tasks, state):
    """Retain the legacy entry point for the manuscript's saved budget sweep."""
    from plot_development_budget_sweep import main as draw_development_results

    draw_development_results(budget_only=True)
