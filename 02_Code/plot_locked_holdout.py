"""Phase-specific development errors and cell-level gains for manuscript Figure 3."""

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from project_paths import project_path
from reference_area_style import BLUE, MINT, RED, YELLOW, error_gap, error_line, export, style

DIGEST = None
MODELS = (("Ridge", MINT, "s"), ("SOFTS", YELLOW, "^"), ("TimeMixer", RED, "o"))
TASKS = (("throughput", "Downlink throughput"), ("prb", "Downlink PRB utilization"))
PHASES = range(4)
POLICIES = ("target_only", "fixed")


def phase_cell_errors(task, model, policy, n_cells):
    """Return four vectors of mean absolute normalized error, one value per cell."""
    if model == "Ridge":
        name = "acquisition_development_budget_sweep.npz"
        tag = "b4_fixed" if policy == "fixed" else "target_only"
        keys = [[f"{task}_p{phase}_{tag}"] for phase in PHASES]
    else:
        tag = model if policy == "fixed" else f"{model}_target_only"
        name = f"recent_forecaster_{tag}_errors.npz"
        keys = [[f"{task}_phase{phase}_seed{seed}" for seed in range(3)] for phase in PHASES]

    rows = []
    with np.load(project_path(name)) as archive:
        for phase_keys in keys:
            seed_errors = np.stack([archive[key] for key in phase_keys])
            if seed_errors.shape[1:] != (601, n_cells) or not np.isfinite(seed_errors).all():
                raise ValueError(f"Unexpected development errors in {name}: {phase_keys}")
            rows.append(seed_errors.mean(axis=(0, 1), dtype=np.float64))
    return np.stack(rows)


def draw(result):
    out = project_path("paper_figures_tables")
    summary = json.loads(project_path("recent_forecaster_comparison.json").read_text())
    n_cells = result["cells"]
    x = np.arange(len(PHASES))
    records, count_records = [], []
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(3, 2, figsize=(7.3, 4.85), sharex=True,
                                 gridspec_kw={"height_ratios": (1, 1, .92)})
        fig.subplots_adjust(left=.091, right=.986, bottom=.095, top=.847,
                            wspace=.20, hspace=.29)
        legend = []
        for col, (task, title) in enumerate(TASKS):
            heads = summary["tasks"][task]["heads"]
            for index, (model, color, marker) in enumerate(MODELS):
                paired = heads[model]["phase_metrics"]
                cells = {policy: phase_cell_errors(task, model, policy, n_cells)
                         for policy in POLICIES}
                for row, metric in enumerate(("nmae", "cell_p90_nmae")):
                    ax = axes[row, col]
                    values = {policy: [v[metric] for v in paired[policy]] for policy in POLICIES}
                    error_gap(ax, x, values["fixed"], values["target_only"], color)
                    for policy in POLICIES:
                        cell_summary = (cells[policy].mean(axis=1) if row == 0
                                        else np.quantile(cells[policy], .9, axis=1))
                        np.testing.assert_allclose(cell_summary, values[policy], rtol=2e-6, atol=5e-7)
                        fixed = policy == "fixed"
                        label = model + (" / fixed 4" if fixed else " / target only")
                        line = error_line(ax, x, values[policy], color, marker, label,
                                          reference=not fixed)
                        if row == 0 and col == 0:
                            legend.append(line)
                        records.append(dict(target=task, metric=metric, model=model,
                                            policy=policy, values=values[policy]))

                # Evaluate the two policies within the same cell and phase before counting.
                counts = (cells["fixed"] < cells["target_only"]).sum(axis=1).tolist()
                bars = axes[2, col].bar(x + (index - 1) * .225, counts, width=.205,
                                        color=color, edgecolor="#464646", linewidth=.35, zorder=3)
                axes[2, col].bar_label(bars, labels=[str(k) for k in counts], padding=1,
                                       fontsize=6.4, color="#222222")
                count_records.append(dict(target=task, model=model, values=counts))

            for row in range(3):
                ax = axes[row, col]
                style(ax)
                ax.set_xlim(-.43, 3.43)
                ax.set_xticks(x)
                ax.tick_params(labelbottom=row == 2)
                label = f"({chr(97 + row * 2 + col)})"
                ax.set_title(f"{label}  {title}" if row == 0 else label,
                             loc="left", fontsize=8.2, pad=2)
                if row < 2:
                    ax.margins(y=.17)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                else:
                    ax.set(ylim=(0, n_cells + 5), yticks=[0, 11, 22, n_cells],
                           xlabel="Target-sampling phase")
                    ax.xaxis.grid(False)
                    ax.set_axisbelow(True)
                if col == 0:
                    ax.set_ylabel(("Mean nMAE", "Cell P90 nMAE", "Cells improved\n(out of 33)")[row],
                                  color=(RED, BLUE, "#303030")[row], fontsize=8)
        fig.legend(handles=legend, ncol=3, loc="upper center", bbox_to_anchor=(.535, .995),
                   fontsize=7.2, frameon=True, edgecolor="#d6d6d6", columnspacing=1.05,
                   handlelength=1.7, borderpad=.32)
        export(fig, out, "figure_2_paired_error_differences")

    source_data = {
        "source": "recent_forecaster_comparison.json", "final_sha256": DIGEST,
        "phase_records": records, "phase_cells_improved": count_records,
        "cell_error_sources": ["acquisition_development_budget_sweep.npz"] + [
            f"recent_forecaster_{tag}_errors.npz"
            for tag in ("SOFTS", "SOFTS_target_only", "TimeMixer", "TimeMixer_target_only")],
        "cells_per_phase": n_cells, "development_origins_per_phase": 601,
        "cell_count_rule": "Strictly lower cell mean error with fixed 4 versus target only for the same model and phase; average absolute normalized errors across origins and, for neural predictors, three seeds.",
        "display": "Top and middle rows: colored ribbons span paired policy errors; cyan dash-dot lines indicate target only. Bottom row: counts of improved cells for each model.",
        "phase_points": "Four discrete sampling phases.", "new_test_runs": 0,
    }
    (out / "figure_3_locked_source_data.json").write_text(
        json.dumps(source_data, indent=2) + "\n", encoding="utf-8")


def main():
    draw({"cells": 33})


if __name__ == "__main__":
    main()
