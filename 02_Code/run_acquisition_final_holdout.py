"""Prepare without opening the reserve, then run the locked holdout evaluation once."""

from project_paths import project_path, DATA_PATH

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from run_acquisition_phases import metrics, paired_metrics
from run_acquisition_robust_ridge import predict_ridge, prepare_ridge, scheduled_target_only, support
from run_acquisition_slot_gain import evaluate
from run_acquisition_state_budget import p90_difference
from run_low_budget import TARGET, TARGET_INTERVAL, WARMUP, calibrate, features, load_panel


TARGETS = {TARGET: "Mbps", "LTE_DL PRB Utilizing Rate(%)": "percentage points"}
ALPHA = 1


def time_indices(times, split):
    reset = np.r_[True, np.diff(times) != np.timedelta64(1, "h")]
    ticks = np.arange(len(times))
    elapsed = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
    candidate = ticks[:-1]
    origins = candidate[(elapsed[candidate] >= WARMUP + TARGET_INTERVAL - 1) & ~reset[candidate + 1]]
    return reset, elapsed, origins[origins + 1 < split], origins[origins >= split]


def evaluate_target(raw, times, split, target, cohort=None):
    reset, elapsed, train, test = time_indices(times, split)
    panel, relevance, order, scale = calibrate(raw, reset, target, split)
    truth = panel[test + 1, :, target]
    train_truth = panel[train + 1, :, target].ravel()
    clock = times[test].astype("datetime64[h]").astype(np.int64)
    fixed_errors, target_errors, rows = [], [], []
    for phase in range(TARGET_INTERVAL):
        fixed, _, _, mask = evaluate(panel, elapsed, target, phase, order, relevance, train, test)
        held, age, observed = scheduled_target_only(panel, target, elapsed, phase)
        assert np.array_equal(mask[:, :, target], observed[:, :, 0])
        assert (mask.sum(axis=(1, 2)) == raw.shape[1] * 4).all()
        fit = prepare_ridge(features(held, age, observed, 0, train), features(held, age, observed, 0, test),
                            train_truth, support(observed, 0, train))
        prediction, _ = predict_ridge(fit, ALPHA)
        target_error = np.abs(prediction.reshape(truth.shape) - truth)
        assert np.isfinite(target_error).all()
        fixed_errors.append(fixed)
        target_errors.append(target_error)
        rows.append(dict(phase=phase, fixed=metrics(fixed), target_only=metrics(target_error),
                         delta_nmae=float((fixed - target_error).mean()),
                         fixed_replay_reads=int(mask[split:].sum()), fixed_scored_origin_reads=int(mask[test].sum()),
                         target_only_replay_reads=int(observed[split:].sum()),
                         target_only_scored_origin_reads=int(observed[test].sum())))
    fixed = np.mean(fixed_errors, axis=0)
    only = np.mean(target_errors, axis=0)
    delta = fixed - only
    result = dict(target_scale=float(scale), evaluation_origins=len(test), windows_per_phase=truth.size,
                  rows=rows, fixed=metrics(fixed), target_only=metrics(only),
                  fixed_mae=float(fixed.mean() * scale), target_only_mae=float(only.mean() * scale),
                  difference=paired_metrics(delta, clock),
                  relative_nmae_change_pct=float(100 * delta.mean() / only.mean()),
                  cell_p90_difference=p90_difference(only, fixed, clock))
    if cohort is None:
        count = int(np.ceil(raw.shape[1] * .2))
        return result, np.argsort(-fixed.mean(axis=0), kind="stable")[:count].tolist()
    result["locked_high_error_cohort"] = dict(
        cells=len(cohort), fixed_nmae=float(fixed[:, cohort].mean()), target_only_nmae=float(only[:, cohort].mean()),
        difference=paired_metrics(delta[:, cohort], clock),
        cells_with_higher_error=int((delta[:, cohort].mean(axis=0) > 0).sum()),
    )
    return result, None


def write_json(path, payload, mode="w"):
    with path.open(mode, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def main():
    root = Path(__file__).resolve().parents[1]
    protocol = project_path("final_holdout_protocol.md")
    preflight = project_path("acquisition_final_preflight.json")
    marker = project_path("acquisition_final_holdout_opened.json")
    final = project_path("acquisition_final_holdout.json")
    data = DATA_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    if marker.exists() or final.exists():
        parser.error("A formal holdout run has already started. Inspect the existing artifacts.")

    before, before_times, _, dev_end, reserve = load_panel(data)
    assert before.shape == (2520, 33, 48) and dev_end == 1890 and reserve == 631
    columns = pd.read_csv(data, nrows=0).columns[2:50].tolist()
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    checked_sources = (
        Path(__file__), project_path("run_acquisition_pilot.py"), project_path("run_low_budget.py"), project_path("run_acquisition_slot_gain.py"),
        project_path("run_acquisition_phases.py"), project_path("run_acquisition_robust_ridge.py"), project_path("run_acquisition_state_budget.py"),
    )
    signature = dict(protocol_sha256=protocol_hash, source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                                 for p in checked_sources},
                     fitting_panel_sha256=hashlib.sha256(before.tobytes()).hexdigest())
    if args.prepare:
        checks = {}
        prior_names = ("acquisition_robust_ridge_later_validation.json", "acquisition_robust_ridge_later_validation_prb.json")
        for (name, unit), prior_name in zip(TARGETS.items(), prior_names):
            results, cells = evaluate_target(before, before_times, dev_end, columns.index(name))
            historical = json.loads((project_path(prior_name)).read_text(encoding="utf-8"))
            expected_fixed = next(r["corrected"]["nmae"] for r in historical["phase_mean_metrics"]
                                  if r["budget"] == 4 and r["policy"] == "fixed")
            expected_only = next(r["nmae"] for r in historical["intermittent_target_only"]
                                 if r["reference_budget"] == 4 and r["phase"] is None)
            np.testing.assert_allclose([results["fixed"]["nmae"], results["target_only"]["nmae"]],
                                       [expected_fixed, expected_only], atol=1e-9, rtol=0)
            checks[name] = dict(cohort_cell_indices=cells, unit=unit, validation_origins=results["evaluation_origins"],
                                prior_fixed_nmae=expected_fixed, prior_target_only_nmae=expected_only)
        write_json(preflight, dict(**signature, held_out_hours=reserve, checks=checks))
        print("Preflight reproduced both prior comparisons and locked each seven-cell cohort.", flush=True)
        return

    prepared = json.loads(preflight.read_text(encoding="utf-8"))
    if any(prepared.get(k) != v for k, v in signature.items()):
        parser.error("Protocol, code or fitting data differ from the preflight record")
    opened = datetime.now(timezone.utc).isoformat()
    write_json(marker, dict(opened_utc=opened, **signature, held_out_hours=reserve), mode="x")
    # The reserved counter records are parsed here, once, for both targets.
    cells = before.shape[1]
    hidden = pd.read_csv(data, skiprows=range(1, len(before) * cells + 1), nrows=reserve * cells,
                         usecols=["Time", *columns])
    assert len(hidden) == reserve * cells and (hidden.groupby("Time").size() == cells).all()
    hidden_times = pd.to_datetime(hidden["Time"].drop_duplicates().astype(str), format="%Y%m%d%H%M%S").to_numpy()
    assert len(hidden_times) == reserve and hidden_times[0] > before_times[-1]
    test_counters = hidden[columns].to_numpy(dtype=np.float64).reshape(reserve, cells, len(columns))
    times = np.concatenate([before_times, hidden_times])
    raw = np.concatenate([before, test_counters])
    results = {}
    for name, unit in TARGETS.items():
        cohort = prepared["checks"][name]["cohort_cell_indices"]
        result, _ = evaluate_target(raw, times, len(before), columns.index(name), cohort=cohort)
        results[name] = dict(unit=unit, **result)
        print(f"{name}: target-only {result['target_only']['nmae']:.6f}; fixed {result['fixed']['nmae']:.6f}", flush=True)
    joint = all(interval[1] < 0 for record in results.values() for interval in record["difference"]["block95"].values())
    write_json(final, dict(**signature, opened_utc=opened, fitting_hours=len(before), holdout_hours=reserve,
                           cells=cells, alpha=ALPHA, primary_replication_both_kpis=joint, targets=results), mode="x")


if __name__ == "__main__":
    main()
