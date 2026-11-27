"""Check four target-read phases on the development period only."""

from project_paths import project_path, DATA_PATH

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from run_low_budget import (
    POLICIES, TARGET_INTERVAL, WARMUP, calibrate, features, fit_ridge,
    load_panel, paired_interval, replay,
)


def metrics(error):
    return dict(nmae=float(error.mean()), cell_p90_nmae=float(np.quantile(error.mean(axis=0), .9)))


def paired_metrics(delta, clock):
    return dict(delta_nmae=float(delta.mean()), block95={str(n): paired_interval(delta, clock, n) for n in (24, 48)})


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=project_path("acquisition_development_phases.json"))
    args = parser.parse_args()

    raw, times, target, dev_end, reserved = load_panel(args.data, development_only=True)
    assert len(raw) == len(times) == dev_end
    train_end = 2 * dev_end // 3
    reset = np.r_[True, np.diff(times) != np.timedelta64(1, "h")]
    ticks = np.arange(dev_end)
    elapsed = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
    values, relevance, aux_order, target_scale = calibrate(raw, reset, target, train_end)
    del raw

    # Require the oldest lag to follow the first possible read in all four phases.
    min_elapsed = WARMUP + TARGET_INTERVAL - 1
    candidate = ticks[:-1]
    origins = candidate[(elapsed[candidate] >= min_elapsed) & ~reset[candidate + 1]]
    train = origins[origins + 1 < train_end]
    valid = origins[origins >= train_end]
    y_train = values[train + 1, :, target].ravel()
    truth = values[valid + 1, :, target]
    clock = times[valid].astype("datetime64[h]").astype(np.int64)
    evaluation_segments = reset.cumsum()[valid] - 1
    rows, errors = [], {}
    budgets = (4, 8)
    phases = range(TARGET_INTERVAL)
    for phase, budget, policy in itertools.product(phases, budgets, POLICIES):
        held, age, observed = replay(values, elapsed, target, TARGET_INTERVAL, budget, policy, aux_order, relevance, phase=phase)
        center, norm, weights, intercept = fit_ridge(features(held, age, observed, target, train), y_train)
        design = features(held, age, observed, target, valid)
        design -= center
        design /= norm
        pred = (design @ weights + intercept).reshape(truth.shape)
        assert np.isfinite(pred).all()
        error = np.abs(pred - truth)
        errors[phase, budget, policy] = error
        reads = int(observed[valid].sum())
        assert reads == truth.size * budget
        peak = int(error.argmax())
        by_segment = {str(s): float(error[evaluation_segments == s].mean()) for s in np.unique(evaluation_segments)}
        rows.append(dict(phase=phase, budget=budget, policy=policy, **metrics(error), segment_nmae=by_segment,
                         peak_absolute_normalized_error=float(error.flat[peak]),
                         max_abs_standardized_feature_at_peak=float(np.abs(design[peak]).max()),
                         evaluation_replay_reads=int(observed[train_end:].sum()), scored_origin_reads=reads,
                         evaluation_target_reads=int(observed[train_end:, :, target].sum()),
                         scored_target_reads=int(observed[valid, :, target].sum())))
        print(f"phase={phase} budget={budget} {policy:12s} nMAE={error.mean():.6f}", flush=True)

    pairs = (("adaptive", "fixed"), ("adaptive", "round_robin"), ("round_robin", "fixed"))
    phase_comparisons, overall_comparisons, overall_metrics = [], [], []
    for budget in budgets:
        for policy in POLICIES:
            mean_error = np.mean([errors[p, budget, policy] for p in phases], axis=0)
            overall_metrics.append(dict(budget=budget, policy=policy, **metrics(mean_error)))
        for policy, control in pairs:
            phase_deltas = [errors[p, budget, policy] - errors[p, budget, control] for p in phases]
            for phase, delta in zip(phases, phase_deltas):
                cell_totals = np.sort(delta.sum(axis=0))
                top_two_fraction = float(cell_totals[-2:].sum() / cell_totals.sum()) if cell_totals.sum() > 0 else None
                phase_comparisons.append(dict(phase=phase, budget=budget, policy=policy, control=control,
                                              two_largest_cell_excess_share=top_two_fraction,
                                              **paired_metrics(delta, clock)))
            # Keep phases, cells and policies paired by evaluation hour.
            overall_comparisons.append(dict(budget=budget, policy=policy, control=control,
                                            **paired_metrics(np.mean(phase_deltas, axis=0), clock)))

    result = dict(cells=values.shape[1], development_hours=dev_end, fitting_hours=train_end,
                  fitting_origins=len(train), evaluation_replay_hours=dev_end - train_end,
                  evaluation_origins=len(valid), windows_per_configuration=truth.size,
                  development_segment_start_indices=ticks[reset].tolist(), min_segment_elapsed=min_elapsed,
                  evaluation_first_origin=str(times[valid[0]]), evaluation_last_origin=str(times[valid[-1]]),
                  target_scale=float(target_scale), horizon_hours=1, target_interval_hours=TARGET_INTERVAL,
                  reserved_hours=reserved, results=rows, phase_comparisons=phase_comparisons,
                  phase_mean_metrics=overall_metrics, phase_mean_comparisons=overall_comparisons)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
