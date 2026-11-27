"""Compare two throughput acquisition strategies at an identical network-wide budget."""

from project_paths import project_path, DATA_PATH

import json
from pathlib import Path

import numpy as np

from run_acquisition_phases import metrics, paired_metrics
from run_acquisition_robust_ridge import scheduled_target_only
from run_acquisition_slot_gain import evaluate
from run_low_budget import TARGET, TARGET_INTERVAL, WARMUP, calibrate, load_panel


def allocate_by_state(target, cutoff):
    def allocate(last, age):
        value = last[:, target]
        known = age[:, target] >= 0
        high = np.flatnonzero(known & (value > cutoff))
        other = np.flatnonzero(known & (value <= cutoff))
        pairs = min(len(high), len(other) // 2)
        recipient = high[np.argsort(-value[high], kind="stable")[:pairs]]
        donor = other[np.argsort(value[other], kind="stable")[: 2 * pairs]]
        budgets = np.full(len(last), 4)
        budgets[recipient] = 8
        budgets[donor] = 2
        return budgets

    return allocate


def p90_difference(fixed, allocated, clock):
    points = np.quantile(allocated.mean(axis=0), .9) - np.quantile(fixed.mean(axis=0), .9)
    cumulative = np.concatenate([np.zeros((1, 2, fixed.shape[1])), np.cumsum(np.stack([fixed, allocated], axis=1), axis=0)])
    intervals = {}
    for block in (24, 48):
        starts = np.flatnonzero(clock[block - 1:] - clock[:1 - block] == block - 1)
        full, rest = divmod(len(clock), block)
        rng = np.random.default_rng(17)
        draw = rng.choice(starts, (4000, full + bool(rest)))
        full_starts = draw[:, :full]
        sums = (cumulative[full_starts + block] - cumulative[full_starts]).sum(axis=1)
        if rest:
            partial = draw[:, -1]
            sums += cumulative[partial + rest] - cumulative[partial]
        results = np.quantile(sums / len(clock), .9, axis=2)
        intervals[str(block)] = np.quantile(results[:, 1] - results[:, 0], [.025, .975]).tolist()
    return dict(delta_p90=float(points), block95=intervals)


def main():
    root = Path(__file__).resolve().parents[1]
    data = DATA_PATH
    raw, times, target, hours, reserved = load_panel(data, development_only=True)
    cutoff = 2 * hours // 3
    cohort_fit = 4 * cutoff // 5
    reset = np.r_[True, np.diff(times) != np.timedelta64(1, "h")]
    ticks = np.arange(hours)
    elapsed = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
    candidate = ticks[:-1]
    origins = candidate[(elapsed[candidate] >= WARMUP + TARGET_INTERVAL - 1) & ~reset[candidate + 1]]
    train = origins[origins + 1 < cutoff]
    test = origins[origins >= cutoff]
    clock = times[test].astype("datetime64[h]").astype(np.int64)
    panel, relevance, rank, target_scale = calibrate(raw, reset, target, cutoff)

    early, early_relevance, early_rank, _ = calibrate(raw[:cutoff], reset[:cutoff], target, cohort_fit)
    early_train = train[train + 1 < cohort_fit]
    early_test = train[train >= cohort_fit]
    cohorts = []
    for phase in range(TARGET_INTERVAL):
        e, *_ = evaluate(early, elapsed, target, phase, early_rank, early_relevance, early_train, early_test)
        cohorts.append(e)
    worst_cells = np.argsort(-np.mean(cohorts, axis=(0, 1)), kind="stable")[:int(np.ceil(panel.shape[1] * .2))]

    fixed_errors, allocated_errors, rows = [], [], []
    for phase in range(TARGET_INTERVAL):
        held, _, _ = scheduled_target_only(panel[:cutoff], target, elapsed[:cutoff], phase)
        high_cut = float(np.quantile(held[train - 1, :, 0], 2/3))
        fixed, _, _, baseline_mask = evaluate(panel, elapsed, target, phase, rank, relevance, train, test)
        dynamic, _, _, mask = evaluate(panel, elapsed, target, phase, rank, relevance, train, test,
                                      allocate=allocate_by_state(target, high_cut))
        assert np.array_equal(mask.sum(axis=(1, 2)), baseline_mask.sum(axis=(1, 2)))
        assert np.array_equal(mask[:, :, target], baseline_mask[:, :, target])
        budget_test = mask[test].sum(axis=2)
        delta = dynamic - fixed
        allocation = {}
        for budget in (2, 4, 8):
            group = budget_test == budget
            allocation[str(budget)] = dict(windows=int(group.sum()),
                                           delta_nmae=float(delta[group].mean()) if group.any() else None)
        fixed_errors.append(fixed)
        allocated_errors.append(dynamic)
        rows.append(dict(phase=phase, cutoff_standardized=high_cut, fixed=metrics(fixed), allocated=metrics(dynamic),
                         mean_comparison=paired_metrics(delta, clock),
                         tail_comparison=p90_difference(fixed, dynamic, clock),
                         locked_cohort_comparison=paired_metrics(delta[:, worst_cells], clock),
                         allocation_at_scored_origins=allocation,
                         actual_reads_full_replay=int(mask.sum()), actual_fixed_reads_full_replay=int(baseline_mask.sum()),
                         actual_reads_evaluation_replay=int(mask[cutoff:].sum()),
                         actual_fixed_reads_evaluation_replay=int(baseline_mask[cutoff:].sum()),
                         actual_reads_scored_origins=int(mask[test].sum()),
                         actual_fixed_reads_scored_origins=int(baseline_mask[test].sum()),
                         actual_target_reads_evaluation=int(mask[cutoff:, :, target].sum())))
        print(f"phase={phase} fixed nMAE={fixed.mean():.6f} allocated={dynamic.mean():.6f}", flush=True)

    fixed = np.mean(fixed_errors, axis=0)
    dynamic = np.mean(allocated_errors, axis=0)
    delta = dynamic - fixed
    cell_delta = delta.mean(axis=0)
    summary = dict(fixed=metrics(fixed), allocated=metrics(dynamic), mean_comparison=paired_metrics(delta, clock),
                   tail_comparison=p90_difference(fixed, dynamic, clock),
                   locked_cohort_fixed_nmae=float(fixed[:, worst_cells].mean()),
                   locked_cohort_allocated_nmae=float(dynamic[:, worst_cells].mean()),
                   locked_cohort_comparison=paired_metrics(delta[:, worst_cells], clock),
                   locked_cohort_cells_with_higher_error=int((cell_delta[worst_cells] > 0).sum()),
                   cells_with_higher_error=int((cell_delta > 0).sum()), max_cell_delta=float(cell_delta.max()))
    result = dict(target=TARGET, alpha=1, target_scale=float(target_scale), development_hours=hours,
                  fitting_hours=cutoff, evaluation_replay_hours=hours-cutoff, evaluation_origins=len(test),
                  windows_per_phase=fixed.size, reserved_hours=reserved, network_budget_per_hour=4 * panel.shape[1],
                  cohort_fitting_hours=cohort_fit, cohort_validation_origins=len(early_test),
                  locked_high_error_cohort_size=len(worst_cells), results=rows, phase_mean=summary)
    (project_path("acquisition_development_state_budget.json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                                    encoding="utf-8")


if __name__ == "__main__":
    main()
