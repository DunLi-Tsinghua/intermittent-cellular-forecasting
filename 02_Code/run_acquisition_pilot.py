"""Offline cellular telemetry replay. The holdout is never scored by this pilot."""

from project_paths import project_path, DATA_PATH

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "LTE_User DL Average Throughput(Mbps)"
HORIZONS = (1, 6)
WARMUP = 24


def replay(values, reset, budget, policy, ranking, scale, seed):
    rng = np.random.default_rng(seed)
    hours, cells, channels = values.shape
    held = np.empty_like(values)
    ages = np.zeros(values.shape, dtype=np.int32)
    observed = np.zeros(values.shape, dtype=bool)
    elapsed = np.zeros(hours, dtype=int)
    channel_ids = np.arange(channels)
    cell_indices = np.arange(cells)[:, None]
    for t in range(hours):
        if reset[t]:
            last = np.zeros((cells, channels))
            age = np.zeros((cells, channels), dtype=int)
            change = np.zeros_like(last)
        else:
            elapsed[t] = elapsed[t - 1] + 1
        if elapsed[t] < WARMUP or budget == channels:
            selected = np.broadcast_to(channel_ids, (cells, channels))
        elif policy == "fixed" or policy == "target_only":
            selected = np.broadcast_to(ranking[:budget], (cells, budget))
        elif policy in ("cycle", "random"):
            if policy == "cycle":
                start = (elapsed[t] - WARMUP) * budget
                selected = np.broadcast_to((start + np.arange(budget)) % channels, (cells, budget))
            else:
                selected = np.argsort(rng.random((cells, channels)), axis=1)[:, :budget]
        else:
            # Score yesterday's held values and ages before revealing today's readings.
            score = np.log1p(age)
            if policy == "age_change":
                score = score + np.minimum(change, 4.0)
            selected = np.argsort(-score, axis=1, kind="stable")[:, :budget]
        idx = (cell_indices, selected)
        fresh = values[t][idx]
        assert np.isfinite(fresh).all()
        change[idx] = np.abs(fresh - last[idx]) / scale[selected]
        last[idx] = fresh
        age += 1
        age[idx] = 0
        observed[t][idx] = True
        assert observed[t].sum() == cells * selected.shape[1]
        held[t], ages[t] = last, age
    return held, ages, observed, elapsed


def features(held, ages, observed, indices):
    lags = (0, 1, 6, 24)
    blocks = [held[indices - lag] for lag in lags]
    blocks.extend([np.log1p(ages[indices]), observed[indices]])
    return np.concatenate(blocks, axis=2).reshape(len(indices) * held.shape[1], -1)


def fit_ridge(x, y):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-10] = 1
    x = (x - mean) / scale
    center = y.mean()
    gram = x.T @ x
    gram.flat[:: gram.shape[0] + 1] += 10.0
    weights = np.linalg.solve(gram, x.T @ (y - center))
    return mean, scale, weights, center


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=project_path("acquisition_pilot_results.json"))
    args = parser.parse_args()
    start = time.perf_counter()
    header = pd.read_csv(args.data, nrows=0).columns.tolist()
    counters = header[2:50]
    assert header[:2] == ["Time", "Cell"] and len(counters) == 48 and TARGET in counters
    frame = pd.read_csv(args.data, usecols=header[:50])
    frame = frame.sort_values(["Time", "Cell"])
    times = pd.to_datetime(frame["Time"].drop_duplicates().astype(str), format="%Y%m%d%H%M%S")
    cells = frame["Cell"].nunique()
    assert not frame.duplicated(["Time", "Cell"]).any()
    assert (frame.groupby("Time").size() == cells).all()
    dev_end = int(0.6 * len(times))
    holdout_start = int(0.8 * len(times))
    values = frame.iloc[: holdout_start * cells][counters].to_numpy(dtype=np.float64).reshape(holdout_start, cells, -1)
    del frame
    reset = times.iloc[:holdout_start].diff().ne(pd.Timedelta(hours=1)).to_numpy()
    segment = reset.cumsum()
    target = counters.index(TARGET)
    scale = values[:dev_end].std(axis=(0, 1))
    target_scale = float(scale[target])
    assert target_scale > 0
    scale[scale < 1e-10] = 1
    valid_pairs = np.flatnonzero(segment[:dev_end - 1] == segment[1:dev_end])
    x = values[valid_pairs].reshape(-1, 48)
    y = values[valid_pairs + 1, :, target].ravel()
    x = x - x.mean(0)
    ranking = np.argsort(-np.abs(x.T @ (y - y.mean()) / np.maximum(x.std(0), 1e-10)), kind="stable")
    methods = ("fixed", "cycle", "random", "age", "age_change")
    results = []
    for budget, policies in ((1, ("target_only",)), (12, methods), (24, methods), (48, ("full",))):
        for policy in policies:
            seeds = (7, 19, 31) if policy == "random" else (7,)
            for seed in seeds:
                order = np.array([target]) if policy == "target_only" else ranking
                held, ages, observed, elapsed = replay(values, reset, budget, policy, order, scale, seed)
                assert np.array_equal(held[observed], values[observed])
                for h in HORIZONS:
                    origins = np.arange(holdout_start - h)
                    origins = origins[(elapsed[origins] >= WARMUP) & (segment[origins] == segment[origins + h])]
                    train = origins[origins + h < dev_end]
                    validation = origins[origins >= dev_end]
                    y_train = values[train + h, :, target].ravel()
                    truth = values[validation + h, :, target]
                    mean, norm, weights, center = fit_ridge(features(held, ages, observed, train), y_train)
                    pred = (((features(held, ages, observed, validation) - mean) / norm) @ weights + center).reshape(truth.shape)
                    assert np.isfinite(pred).all()
                    metrics = {}
                    for name, prediction in (
                        ("ridge", pred),
                        ("last_observed", held[validation, :, target]),
                        ("seasonal24", held[validation + h - WARMUP, :, target]),
                    ):
                        error = np.abs(prediction - truth) / target_scale
                        metrics[name] = {"nmae": float(error.mean()), "cell_p90_nmae": float(np.quantile(error.mean(0), 0.9))}
                    results.append(dict(budget=budget, policy=policy, seed=seed, horizon=h, metrics=metrics,
                                        validation_origins=len(validation), validation_reads=int(observed[dev_end:].sum()),
                                        warmup_reads=int(observed[elapsed < WARMUP].sum())))
    output = dict(cells=cells, timestamps=len(times), development_hours=dev_end,
                  validation_hours=holdout_start-dev_end, reserved_hours=len(times)-holdout_start,
                  target=TARGET, target_scale=target_scale, elapsed_seconds=time.perf_counter()-start, results=results)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(results)} validation comparisons to {args.output.name} in {output['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
