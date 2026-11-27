"""Compare coverage-constrained Ridge in development or on the later validation period."""

from project_paths import project_path, DATA_PATH

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_acquisition_phases import metrics, paired_metrics
from run_low_budget import POLICIES, TARGET, TARGET_INTERVAL, WARMUP, calibrate, features, load_panel, replay


ALPHAS = (1, 10, 100, 1000, 10000)
MIN_OBSERVED_FRACTION = .01
MIN_OBSERVED_CELLS = 5
STANDARDIZED_LIMIT = 6
LAGS = (0, 1, 6, 24)
CONFIGURATIONS = tuple(itertools.product(range(TARGET_INTERVAL), (4, 8), POLICIES))


def support(observed, target, origins):
    auxiliary = np.arange(observed.shape[2]) != target

    def coverage(mask):
        return mask.mean(axis=(0, 1)), mask.any(axis=0).sum(axis=0)

    target_current = np.ones(WARMUP + 1), np.full(WARMUP + 1, observed.shape[1])
    lag_support = [coverage(observed[origins - lag][:, :, auxiliary]) for lag in LAGS]
    state_support = coverage(observed[origins])
    return tuple(np.concatenate(group) for group in zip(target_current, *lag_support, *([state_support] * 3)))


def prepare_ridge(train_x, eval_x, y, coverage, *, filter_features=True, clip=True):
    fraction, cell_count = coverage
    spread = train_x.std(axis=0)
    keep = np.ones(train_x.shape[1], dtype=bool)
    if filter_features:
        keep = (fraction >= MIN_OBSERVED_FRACTION) & (cell_count >= MIN_OBSERVED_CELLS) & (spread >= 1e-10)
    spread[spread < 1e-10] = 1
    mean = train_x.mean(axis=0)
    train_z = (train_x[:, keep] - mean[keep]) / spread[keep]
    eval_z = (eval_x[:, keep] - mean[keep]) / spread[keep]
    if clip:
        np.clip(train_z, -STANDARDIZED_LIMIT, STANDARDIZED_LIMIT, out=train_z)
        np.clip(eval_z, -STANDARDIZED_LIMIT, STANDARDIZED_LIMIT, out=eval_z)
    # Recenter after clipping so the intercept is not penalized.
    post_clip_mean = train_z.mean(axis=0) if clip else 0
    train_z -= post_clip_mean
    eval_z -= post_clip_mean
    intercept = y.mean()
    gram = train_z.T @ train_z
    rhs = train_z.T @ (y - intercept)
    return gram, rhs, eval_z, intercept, keep


def predict_ridge(prepared, alpha):
    gram, rhs, eval_z, intercept, _ = prepared
    penalized = gram.copy()
    penalized.flat[:: len(penalized) + 1] += alpha
    weights = np.linalg.solve(penalized, rhs)
    return eval_z @ weights + intercept, weights


def scheduled_target_only(panel, target, elapsed, phase):
    ticks = np.arange(len(panel))
    read_hour = elapsed % TARGET_INTERVAL == phase
    latest = np.maximum.accumulate(np.where(read_hour, ticks, -1))
    available = latest >= ticks - elapsed
    held = np.zeros(panel.shape[:2] + (1,))
    held[available, :, 0] = panel[latest[available], :, target]
    ages = np.broadcast_to(np.where(available, ticks - latest, -1)[:, None, None], held.shape)
    observed = np.broadcast_to(read_hour[:, None, None], held.shape)
    return held, ages, observed


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--later-validation", action="store_true", help="Reuse the frozen development penalties")
    parser.add_argument("--target", default=TARGET)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.target != TARGET and args.output is None:
        parser.error("An alternate target requires --output")
    raw, times, target, dev_end, reserved = load_panel(args.data, development_only=not args.later_validation,
                                                       target_name=args.target)
    study_end = len(times)
    outer_end = dev_end if args.later_validation else 2 * dev_end // 3
    inner_end = 4 * outer_end // 5
    reset = np.r_[True, np.diff(times) != np.timedelta64(1, "h")]
    ticks = np.arange(study_end)
    elapsed = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
    eligible = ticks[:-1][(elapsed[:-1] >= WARMUP + TARGET_INTERVAL - 1) & ~reset[1:]]

    def run_split(fit_end, eval_end):
        panel, relevance, order, scale = calibrate(raw[:eval_end], reset[:eval_end], target, fit_end)
        train = eligible[eligible + 1 < fit_end]
        valid = eligible[(eligible >= fit_end) & (eligible + 1 < eval_end)]
        return panel, relevance, order, float(scale), train, valid

    def design(split, phase, budget, policy):
        panel, relevance, order, _, train, valid = split
        held, age, observed = replay(panel, elapsed[:len(panel)], target, TARGET_INTERVAL, budget, policy, order, relevance, phase=phase)
        train_x = features(held, age, observed, target, train)
        eval_x = features(held, age, observed, target, valid)
        return train_x, eval_x, panel[train + 1, :, target].ravel(), support(observed, target, train), observed

    if args.later_validation:
        selected = {4: 1, 8: 10}
        inner_end = tuning_origins = tuning = None
        print(f"Using frozen development penalties: {selected}", flush=True)
    else:
        inner = run_split(inner_end, outer_end)
        tuning_origins = len(inner[-1])
        inner_truth = inner[0][inner[-1] + 1, :, target].ravel()
        tuning = {budget: {alpha: [] for alpha in ALPHAS} for budget in (4, 8)}
        for phase, budget, policy in CONFIGURATIONS:
            *inputs, _ = design(inner, phase, budget, policy)
            trained = prepare_ridge(*inputs)
            for alpha in ALPHAS:
                pred, _ = predict_ridge(trained, alpha)
                tuning[budget][alpha].append(float(np.abs(pred - inner_truth).mean()))
        tuning = {budget: {alpha: float(np.mean(scores)) for alpha, scores in means.items()} for budget, means in tuning.items()}
        selected = {budget: min(means, key=means.get) for budget, means in tuning.items()}
        print(f"Inner split selected one shared alpha per budget: {selected}", flush=True)

    outer = run_split(outer_end, study_end)
    valid = outer[-1]
    truth = outer[0][valid + 1, :, target]
    clock = times[valid].astype("datetime64[h]").astype(np.int64)
    segment = reset.cumsum()[valid] - 1
    columns = pd.read_csv(args.data, nrows=0).columns[2:50].tolist()
    auxiliaries = [name for j, name in enumerate(columns) if j != target]
    names = [f"target at lag {i}" for i in range(WARMUP + 1)]
    names += [f"{name} at lag {lag}" for lag in LAGS for name in auxiliaries]
    names += [f"{name}: {state}" for state in ("log age", "unseen indicator", "read indicator") for name in columns]
    raw_errors, corrected_errors, records, diagnostic = {}, {}, [], {}
    for phase, budget, policy in CONFIGURATIONS:
        *inputs, observed = design(outer, phase, budget, policy)
        base = prepare_ridge(*inputs, filter_features=False, clip=False)
        corrected = prepare_ridge(*inputs)
        original, weights = predict_ridge(base, 10)
        robust, _ = predict_ridge(corrected, selected[budget])
        before = np.abs(original.reshape(truth.shape) - truth)
        after = np.abs(robust.reshape(truth.shape) - truth)
        assert np.isfinite(after).all()
        raw_errors[phase, budget, policy] = before
        corrected_errors[phase, budget, policy] = after
        records.append(dict(phase=phase, budget=budget, policy=policy, features_retained=int(corrected[-1].sum()),
                            evaluation_reads=int(observed[outer_end:].sum()),
                            evaluation_target_reads=int(observed[outer_end:, :, target].sum()),
                            scored_origin_reads=int(observed[valid].sum()),
                            original=metrics(before), corrected=metrics(after)))
        if args.target == TARGET and not args.later_validation and (phase, budget, policy) == (3, 4, "adaptive"):
            peak = int(before.argmax())
            terms = base[2][peak] * weights
            largest = np.argsort(-np.abs(terms))[:5]
            diagnostic = dict(original_peak_error=float(before.flat[peak]), corrected_peak_error=float(after.max()),
                              original_at_same_origin=float(before.flat[peak]), corrected_at_same_origin=float(after.flat[peak]),
                              largest_peak_terms=[dict(feature=names[j], z=float(base[2][peak, j]), contribution=float(terms[j]),
                                                       direct_read_fraction=float(inputs[-1][0][j]), supporting_cells=int(inputs[-1][1][j]),
                                                       retained=bool(corrected[-1][j])) for j in largest],
                              original_segment_nmae={str(s): float(before[segment == s].mean()) for s in np.unique(segment)},
                              corrected_segment_nmae={str(s): float(after[segment == s].mean()) for s in np.unique(segment)})
            for label, filtering, clipping in (("coverage_only", True, False), ("clip_only", False, True), ("both_alpha_10", True, True)):
                variant = prepare_ridge(*inputs, filter_features=filtering, clip=clipping)
                prediction, _ = predict_ridge(variant, 10)
                errors = np.abs(prediction.reshape(truth.shape) - truth)
                diagnostic[label] = dict(**metrics(errors), peak_error=float(errors.max()))
        print(f"phase={phase} budget={budget} {policy:12s} {before.mean():.6f} -> {after.mean():.6f}", flush=True)

    summary, comparisons = [], []
    for budget in (4, 8):
        for policy in POLICIES:
            before = np.mean([raw_errors[p, budget, policy] for p in range(4)], axis=0)
            after = np.mean([corrected_errors[p, budget, policy] for p in range(4)], axis=0)
            summary.append(dict(budget=budget, policy=policy, original=metrics(before), corrected=metrics(after)))
        for control in ("fixed", "round_robin"):
            deltas = [corrected_errors[p, budget, "adaptive"] - corrected_errors[p, budget, control] for p in range(4)]
            comparisons.append(dict(budget=budget, control=control, phases=[paired_metrics(d, clock) for d in deltas],
                                    phase_mean=paired_metrics(np.mean(deltas, axis=0), clock)))

    target_only = []
    if args.later_validation:
        panel, _, _, _, train, valid = outer
        by_budget = {4: [], 8: []}
        for phase in range(TARGET_INTERVAL):
            held, age, observed = scheduled_target_only(panel, target, elapsed, phase)
            y = panel[train + 1, :, target].ravel()
            baseline = prepare_ridge(features(held, age, observed, 0, train), features(held, age, observed, 0, valid),
                                     y, support(observed, 0, train))
            for budget, alpha in selected.items():
                pred, _ = predict_ridge(baseline, alpha)
                abs_error = np.abs(pred.reshape(truth.shape) - truth)
                by_budget[budget].append(abs_error)
                target_only.append(dict(phase=phase, reference_budget=budget, alpha=alpha,
                                        evaluation_reads=int(observed[outer_end:].sum()), **metrics(abs_error)))
        for budget, errors_by_phase in by_budget.items():
            mean_error = np.mean(errors_by_phase, axis=0)
            differences = {}
            for policy in POLICIES:
                policy_mean = np.mean([corrected_errors[p, budget, policy] for p in range(TARGET_INTERVAL)], axis=0)
                differences[policy] = paired_metrics(policy_mean - mean_error, clock)
            target_only.append(dict(phase=None, reference_budget=budget, alpha=selected[budget], **metrics(mean_error),
                                    policy_minus_target_only=differences))

    result = dict(target=args.target, later_validation=args.later_validation, development_hours=dev_end, fitting_hours=outer_end,
                  evaluation_hours=study_end - outer_end, inner_fitting_hours=inner_end,
                  internal_tuning_origins=tuning_origins, evaluation_origins=len(valid), windows_per_configuration=truth.size,
                  target_scale=outer[3], reserved_hours=reserved, min_direct_read_fraction=MIN_OBSERVED_FRACTION,
                  min_observed_cells=MIN_OBSERVED_CELLS, standardized_limit=STANDARDIZED_LIMIT, tuning_nmae=tuning,
                  selected_alpha=selected, phase3_budget4_diagnostic=diagnostic, results=records,
                  phase_mean_metrics=summary, corrected_adaptive_comparisons=comparisons,
                  intermittent_target_only=target_only)
    default_name = "acquisition_robust_ridge_later_validation.json" if args.later_validation else "acquisition_robust_ridge.json"
    output = args.output if args.output is not None else project_path(default_name)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
