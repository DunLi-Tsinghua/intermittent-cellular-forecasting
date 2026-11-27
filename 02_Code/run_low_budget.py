"""One-hour Ridge validation under exact per-cell acquisition budgets."""

from project_paths import project_path, DATA_PATH

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_acquisition_pilot import TARGET, WARMUP, fit_ridge


POLICIES = ("fixed", "round_robin", "adaptive")
TARGET_INTERVAL = 4


def load_panel(path, *, development_only=False, target_name=TARGET):
    keys = pd.read_csv(path, usecols=["Time", "Cell"])
    times = pd.to_datetime(keys["Time"].drop_duplicates().astype(str), format="%Y%m%d%H%M%S")
    cell_ids = keys["Cell"].drop_duplicates().to_numpy()
    cells = len(cell_ids)
    assert times.is_monotonic_increasing and len(keys) == len(times) * cells
    assert np.array_equal(keys["Cell"].to_numpy().reshape(-1, cells), np.broadcast_to(cell_ids, (len(times), cells)))
    assert np.array_equal(keys["Time"].to_numpy(), np.repeat(keys["Time"].drop_duplicates(), cells))
    dev_end, val_end = int(.6 * len(times)), int(.8 * len(times))
    columns = pd.read_csv(path, nrows=0).columns[2:50].tolist()
    target_index = columns.index(target_name)
    # Only parse counter values for the requested prefix.
    read_end = dev_end if development_only else val_end
    values = pd.read_csv(path, nrows=read_end * cells, usecols=columns).to_numpy(dtype=np.float64)
    values = values.reshape(read_end, cells, len(columns))
    return values, times.iloc[:read_end].to_numpy(), target_index, dev_end, len(times) - val_end


def replay(values, elapsed, target, interval, budget, policy, aux_order, relevance, *, phase=0, choose_aux=None, allocate=None):
    hours, cells, channels = values.shape
    held = np.empty_like(values)
    observed = np.zeros(values.shape, dtype=bool)
    ages = np.empty(values.shape, dtype=np.int16)
    cell_index = np.arange(cells)[:, None]
    if allocate is not None and (choose_aux is not None or policy != "fixed"):
        raise ValueError("Variable budgets require a fixed auxiliary ordering")
    for t, segment_hour in enumerate(elapsed):
        if segment_hour == 0:
            last = np.zeros((cells, channels))
            age = np.full((cells, channels), -1, dtype=np.int16)
            last_change = np.zeros_like(last)
            cursor = 0
        sample_target = segment_hour % interval == phase
        slots = budget - int(sample_target)
        if allocate is not None:
            read_counts = allocate(last, age)
            assert read_counts.shape == (cells,) and read_counts.sum() == cells * budget
            assert ((read_counts >= int(sample_target)) & (read_counts <= len(aux_order) + int(sample_target))).all()
            selected = np.arange(len(aux_order)) < (read_counts - int(sample_target))[:, None]
            rows, cols = np.nonzero(selected)
            cols = aux_order[cols]
            if sample_target:
                rows = np.r_[rows, np.arange(cells)]
                cols = np.r_[cols, np.full(cells, target)]
            idx = rows, cols
        elif choose_aux is not None:
            selected = choose_aux(segment_hour, slots, last, age)
        elif policy == "fixed":
            selected = np.broadcast_to(aux_order[:slots], (cells, slots))
        elif policy == "round_robin":
            selected = np.broadcast_to(aux_order[(cursor + np.arange(slots)) % len(aux_order)], (cells, slots))
            cursor += slots
        else:
            # Rank auxiliary channels using only already acquired readings.
            age_for_next_read = np.where(age < 0, segment_hour + 1, age + 1)
            priority = (0.1 + relevance[aux_order]) * np.log1p(age_for_next_read[:, aux_order])
            priority *= 1 + last_change[:, aux_order]
            selected = aux_order[np.argsort(-priority, axis=1, kind="stable")[:, :slots]]
        if allocate is None:
            if sample_target:
                selected = np.column_stack([np.full(cells, target), selected])
            idx = cell_index, selected
        fresh = values[t][idx]
        assert np.isfinite(fresh).all()
        last_change[idx] = np.where(age[idx] < 0, 0, np.minimum(np.abs(fresh - last[idx]), 3))
        last[idx] = fresh
        age = np.where(age < 0, -1, age + 1).astype(np.int16, copy=False)
        age[idx] = 0
        observed[t][idx] = True
        held[t], ages[t] = last, age

    if allocate is None:
        assert (observed.sum(axis=2) == budget).all()
    else:
        assert (observed.sum(axis=(1, 2)) == cells * budget).all()
    target_schedule = elapsed % interval == phase
    assert (observed[:, :, target] == target_schedule[:, None]).all()
    return held, ages, observed


def features(held, ages, observed, target, origins):
    # Dense target history plus sparse auxiliary lags, with explicit missingness/age.
    target_history = held[origins[:, None] - np.arange(WARMUP + 1), :, target].transpose(0, 2, 1)
    inputs = [target_history]
    aux = np.arange(held.shape[2]) != target
    for lag in (0, 1, 6, 24):
        inputs.append(held[origins - lag][:, :, aux])
    age = ages[origins]
    inputs.extend([np.log1p(np.maximum(age, 0)), age < 0, observed[origins]])
    return np.concatenate(inputs, axis=2).reshape(len(origins) * held.shape[1], -1)


def paired_interval(delta, clock, block):
    hourly = delta.mean(axis=1)
    contiguous = clock[block - 1:] - clock[: 1 - block] == block - 1
    candidates = np.lib.stride_tricks.sliding_window_view(hourly, block)[contiguous]
    rng = np.random.default_rng(17)
    picks = rng.integers(len(candidates), size=(4000, int(np.ceil(len(hourly) / block))))
    means = candidates[picks].reshape(len(picks), -1)[:, : len(hourly)].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def calibrate(raw, reset, target, train_end):
    dev_pairs = np.flatnonzero(~reset[1:train_end])
    mean = raw[:train_end].mean(axis=(0, 1))
    scale = raw[:train_end].std(axis=(0, 1))
    assert scale[target] > 0
    scale[scale < 1e-10] = 1
    values = (raw - mean) / scale
    x = values[dev_pairs].reshape(-1, values.shape[2])
    y = values[dev_pairs + 1, :, target].ravel()
    x -= x.mean(0)
    centered = y - y.mean()
    denom = np.linalg.norm(x, axis=0) * np.linalg.norm(centered)
    relevance = np.divide(np.abs(x.T @ centered), denom, out=np.zeros_like(denom), where=denom > 0)
    aux_order = np.argsort(-relevance, kind="stable")
    aux_order = aux_order[aux_order != target]
    return values, relevance, aux_order, scale[target]


def main():
    start = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=project_path("low_budget_validation.json"))
    args = parser.parse_args()
    raw, times, target, dev_end, reserved = load_panel(args.data)
    reset = np.r_[True, np.diff(times) != np.timedelta64(1, "h")]
    ticks = np.arange(len(times))
    elapsed = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
    values, relevance, aux_order, target_scale = calibrate(raw, reset, target, dev_end)
    del raw

    candidate = ticks[:-1]
    eligible = candidate[(elapsed[candidate] >= WARMUP) & ~reset[candidate + 1]]
    train = eligible[eligible + 1 < dev_end]
    valid = eligible[eligible >= dev_end]
    y_train = values[train + 1, :, target].ravel()
    truth = values[valid + 1, :, target]
    clock = times[valid].astype("datetime64[h]").astype(np.int64)
    rows, errors = [], {}

    def evaluate(interval, budget, policy, label):
        held, age, observed = replay(values, elapsed, target, interval, budget, policy, aux_order, relevance)
        center, norm, weights, intercept = fit_ridge(features(held, age, observed, target, train), y_train)
        design = features(held, age, observed, target, valid)
        prediction = (((design - center) / norm) @ weights + intercept).reshape(truth.shape)
        assert np.isfinite(prediction).all()
        err = np.abs(prediction - truth)
        target_ages = age[valid, :, target]
        target_by_age = {
            str(a): {"windows": int((target_ages == a).sum()), "nmae": float(err[target_ages == a].mean())}
            for a in np.unique(target_ages)
        }
        errors[interval, budget, label] = err
        rows.append(dict(target_interval_hours=interval, budget=budget, policy=label,
                         nmae=float(err.mean()), cell_p90_nmae=float(np.quantile(err.mean(axis=0), .9)),
                         validation_replay_reads=int(observed[dev_end:].sum()),
                         scored_origin_reads=int(observed[valid].sum()),
                         validation_target_reads=int(observed[dev_end:, :, target].sum()),
                         initialization_reads=int(observed[elapsed < WARMUP].sum()), by_target_age=target_by_age))
        print(f"target interval={interval} budget={budget} {label:12s} nMAE={err.mean():.6f}", flush=True)

    evaluate(1, 1, "fixed", "target_only")
    for interval in (1, TARGET_INTERVAL):
        for budget in (2, 4, 8):
            for policy in POLICIES:
                evaluate(interval, budget, policy, policy)

    comparisons = []
    for row in rows[1:]:
        interval, budget, policy = (row[k] for k in ("target_interval_hours", "budget", "policy"))
        controls = {"fixed": (), "round_robin": ("fixed",), "adaptive": ("fixed", "round_robin")}[policy]
        references = [(budget, control) for control in controls]
        if policy == "fixed" and interval == 1:
            references.append((1, "target_only"))
        for control_budget, control in references:
            delta = errors[interval, budget, policy] - errors[interval, control_budget, control]
            comparisons.append(dict(target_interval_hours=interval, budget=budget, policy=policy,
                                    control_budget=control_budget, control=control,
                                    delta_nmae=float(delta.mean()),
                                    block95={str(b): paired_interval(delta, clock, b) for b in (24, 48)}))

    result = dict(cells=values.shape[1], development_hours=dev_end, development_origins=len(train),
                  validation_hours=len(times) - dev_end, validation_origins=len(valid), windows=truth.size,
                  first_origin=str(times[valid[0]]), last_origin=str(times[valid[-1]]), reserved_hours=reserved,
                  target=TARGET, target_scale=float(target_scale), history_hours=WARMUP + 1, horizon_hours=1,
                  elapsed_seconds=time.perf_counter() - start, results=rows, paired_comparisons=comparisons)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
