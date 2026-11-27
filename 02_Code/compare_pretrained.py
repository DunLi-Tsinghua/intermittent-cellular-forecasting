"""Compare local Chronos-2 with Ridge on identical fixed-subset validation windows."""

from project_paths import project_path, DATA_PATH

import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from run_acquisition_pilot import TARGET, WARMUP, fit_ridge, replay


def paired_interval(error_difference, starts, block_size):
    series = error_difference.mean(axis=1)
    valid = np.flatnonzero(starts[block_size - 1:] - starts[: 1 - block_size] == block_size - 1)
    blocks = np.lib.stride_tricks.sliding_window_view(series, block_size)[valid]
    if not len(blocks):
        raise ValueError("No contiguous validation blocks")
    rng = np.random.default_rng(17)
    draw = rng.integers(len(blocks), size=(4000, int(np.ceil(len(series) / block_size))))
    means = blocks[draw].reshape(len(draw), -1)[:, : len(series)].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=[12, 24], default=12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256, help="Series per Chronos batch")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = DATA_PATH
    columns = pd.read_csv(data, nrows=0).columns[:50].tolist()
    frame = pd.read_csv(data, usecols=columns).sort_values(columns[:2])
    counts = frame.groupby("Time").size()
    cells = int(counts.iloc[0])
    assert (counts == cells).all() and not frame.duplicated(columns[:2]).any()
    times = pd.to_datetime(counts.index.astype(str), format="%Y%m%d%H%M%S")
    dev, end = int(.6 * len(times)), int(.8 * len(times))
    x = frame[columns[2:]].iloc[: end * cells].to_numpy(dtype=np.float32).reshape(end, cells, 48)
    del frame
    reset = np.r_[True, np.diff(times[:end].to_numpy()) != np.timedelta64(1, "h")]
    segment = reset.cumsum()
    target = columns[2:].index(TARGET)
    scale = x[:dev].std(axis=(0, 1), dtype=np.float64)
    pairs = np.flatnonzero(segment[:dev - 1] == segment[1:dev])
    inputs = x[pairs].reshape(-1, 48).astype(np.float64)
    truth = x[pairs + 1, :, target].ravel().astype(np.float64)
    inputs -= inputs.mean(axis=0)
    ranking = np.argsort(-np.abs(inputs.T @ (truth - truth.mean()) / np.maximum(inputs.std(axis=0), 1e-10)), kind="stable")
    del inputs
    chosen = ranking[: args.budget]
    assert target in chosen
    slot = int(np.flatnonzero(chosen == target)[0])
    held, _, observed, elapsed = replay(x, reset, args.budget, "fixed", ranking, np.maximum(scale, 1e-10), 7)
    origin = np.arange(end - 1)
    origin = origin[(elapsed[origin] >= WARMUP) & (segment[origin] == segment[origin + 1])]
    dev_origin = origin[origin + 1 < dev]
    val_origin = origin[origin >= dev]
    if args.smoke:
        val_origin = val_origin[:4]
    assert observed[val_origin[:, None] - np.arange(WARMUP + 1)][:, :, :, chosen].all()
    replay_reads = int(observed[dev:end].sum())
    scored_origin_reads = int(observed[val_origin].sum())
    initialization_reads = int(observed[elapsed < WARMUP].sum())
    assert scored_origin_reads == len(val_origin) * cells * args.budget

    def windows(indices):
        # (origin, cell, selected channel, chronological hour)
        return held[indices[:, None] - np.arange(WARMUP, -1, -1)][:, :, :, chosen].transpose(0, 2, 3, 1).copy()

    dev_window = windows(dev_origin)
    val = windows(val_origin).reshape(-1, args.budget, WARMUP + 1)
    y = x[val_origin + 1, :, target]
    dev_y = x[dev_origin + 1, :, target].ravel()
    dev_x = dev_window.reshape(-1, args.budget * (WARMUP + 1))
    ridge_mean, ridge_scale, coefficient, center = fit_ridge(dev_x, dev_y)
    ridge = ((val.reshape(len(val), -1) - ridge_mean) / ridge_scale @ coefficient + center).reshape(y.shape)
    ridge_mean, ridge_scale, coefficient, center = fit_ridge(dev_window[:, :, slot, :].reshape(-1, WARMUP + 1), dev_y)
    ridge_target = ((val[:, slot] - ridge_mean) / ridge_scale @ coefficient + center).reshape(y.shape)
    del dev_x, dev_window, held, observed

    pipeline = Chronos2Pipeline.from_pretrained(str(args.model), device_map=args.device, local_files_only=True)

    def predict(inputs, target_slot):
        outcome = []
        chunk_size = max(1, args.batch_size // inputs.shape[1])
        for left in range(0, len(inputs), chunk_size):
            chunk = torch.from_numpy(inputs[left:left + chunk_size].astype(np.float32, copy=False))
            quantiles, _ = pipeline.predict_quantiles(
                list(chunk), prediction_length=1, quantile_levels=[0.5],
                batch_size=args.batch_size, cross_learning=False,
            )
            outcome.extend(float(item[target_slot, 0, 0]) for item in quantiles)
            if left and left % (chunk_size * 200) == 0:
                print(f"  completed {left}/{len(inputs)} windows", flush=True)
        result = np.asarray(outcome)
        assert result.shape == (len(inputs),) and np.isfinite(result).all()
        return result

    probe = val[:8]
    changed = probe.copy()
    auxiliary = np.arange(args.budget) != slot
    changed[:, auxiliary] = changed[::-1, auxiliary].copy()
    assert np.array_equal(changed[:, slot], probe[:, slot])
    probe_prediction = predict(probe, slot)
    shift = np.abs(probe_prediction - predict(changed, slot))
    assert shift.max() > 1e-6, "Model did not respond to the auxiliary-channel probe"
    solo = predict(probe[:1], slot)[0]
    np.testing.assert_allclose(probe_prediction[0], solo, rtol=1e-5, atol=1e-5)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    forecast = predict(val, slot).reshape(y.shape)
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    univariate = predict(val[:, slot:slot + 1], 0).reshape(y.shape)
    errors = {name: abs(pred - y) / scale[target] for name, pred in (
        ("ridge", ridge), ("ridge_target_only", ridge_target),
        ("chronos2", forecast), ("chronos2_target_only", univariate),
        ("persistence", val[:, slot, -1].reshape(y.shape)),
        ("seasonal24", val[:, slot, -24].reshape(y.shape)),
    )}
    with (args.model / "model.safetensors").open("rb") as weights:
        weight_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    result = dict(
        smoke=args.smoke, budget=args.budget, history_hours=WARMUP + 1, horizon_hours=1,
        windows=int(y.size), validation_hours=len(val_origin), cells=cells, development_hours=len(dev_origin),
        reserved_hours=len(times)-end, selected_channels=[columns[i + 2] for i in chosen],
        first_origin=str(times[val_origin[0]]), last_origin=str(times[val_origin[-1]]),
        validation_replay_reads=replay_reads, scored_origin_reads=scored_origin_reads,
        shared_initialization_reads=initialization_reads,
        probe_mean_abs_change=float(shift.mean()), probe_max_abs_change=float(shift.max()),
        probe_batch_isolation_abs_delta=float(abs(probe_prediction[0] - solo)),
        nmae={k: float(v.mean()) for k, v in errors.items()},
        cell_p90_nmae={k: float(np.quantile(v.mean(axis=0), .9)) for k, v in errors.items()},
        gpu_peak_allocated_mib=None if peak is None else peak / 2**20, multivariate_seconds=seconds,
        device=args.device, torch_version=torch.__version__, chronos_version=version("chronos-forecasting"),
        weights_sha256=weight_hash,
    )
    if not args.smoke:
        delta = errors["chronos2"] - errors["ridge"]
        origin_hours = times[val_origin].to_numpy(dtype="datetime64[h]").astype(np.int64)
        result["chronos2_minus_ridge_block95"] = {
            str(n): paired_interval(delta, origin_hours, n) for n in (24, 48)
        }
    out = project_path(("pretrained_smoke" if args.smoke else "pretrained_validation") + f"_{args.budget}.json")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
