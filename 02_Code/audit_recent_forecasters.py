"""Independently check the saved development-only forecaster results."""

from project_paths import project_path, DATA_PATH

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("throughput", "prb")
SEEDS = (0, 1, 2)
PHASES = (0, 1, 2, 3)
TOL = 3e-7


def read_json(name):
    return json.loads((project_path(name)).read_text(encoding="utf-8"))


def require_close(actual, expected, label):
    np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0, err_msg=label)


def check_metrics(record, errors, label):
    mean = np.mean(errors, dtype=np.float64)
    p90 = np.quantile(np.mean(errors, axis=0, dtype=np.float64), 0.9)
    require_close((record["nmae"], record["cell_p90_nmae"]), (mean, p90), label)


def resampled_hours(clock, block):
    starts = [
        start for start in range(len(clock) - block + 1)
        if np.all(np.diff(clock[start : start + block]) == 1)
    ]
    count = (len(clock) + block - 1) // block
    rng = np.random.default_rng(17)
    samples = np.asarray(starts)[rng.integers(len(starts), size=(4000, count))]
    return (samples[..., None] + np.arange(block)).reshape(4000, -1)[:, : len(clock)]


def block_interval(difference, clock, block):
    hourly = np.mean(difference, axis=1, dtype=np.float64)
    replicates = hourly[resampled_hours(clock, block)].mean(axis=1)
    return np.quantile(replicates, (0.025, 0.975))


def p90_interval(fixed, target_only, clock, block):
    replicates = []
    for hours in np.array_split(resampled_hours(clock, block), 80):
        fixed_p90 = np.quantile(fixed[hours].mean(axis=1), 0.9, axis=1)
        target_p90 = np.quantile(target_only[hours].mean(axis=1), 0.9, axis=1)
        replicates.append(fixed_p90 - target_p90)
    return np.quantile(np.concatenate(replicates), (0.025, 0.975))


def load_adapter():
    # Extract only the two data-free functions without importing the runner.
    path = project_path("run_recent_forecasters.py")
    functions = {"feature_coordinates", "tensorize"}
    parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parsed.body = [
        node for node in parsed.body
        if isinstance(node, ast.FunctionDef) and node.name in functions
    ]
    env = {"np": np}
    exec(compile(parsed, str(path), "exec"), env)
    return env["tensorize"]


def check_mapping(mapping, raw_channels, tensorize):
    coordinates = [tuple(pair) for pair in mapping["coordinates"]]
    groups = [tuple(pair) for pair in mapping["groups"]]
    assert len(coordinates) == len(set(coordinates)) == mapping["retained_columns"]
    assert len(groups) == len(set(groups)) == mapping["channels"]
    assert set(channel for _, channel in coordinates) == set(range(len(groups)))
    target = groups[0][1]
    assert groups[0][0] == "held" and 0 <= target < raw_channels

    # Rebuild expected ordering independently of the production coordinate list.
    possible = [(position, ("held", target)) for position in reversed(range(25))]
    for position in (24, 23, 18, 0):
        possible.extend((position, ("held", j)) for j in range(raw_channels) if j != target)
    for kind in ("age", "unseen", "read"):
        possible.extend((24, (kind, j)) for j in range(raw_channels))
    saved = [(position, groups[channel]) for position, channel in coordinates]
    assert all(item in possible for item in saved)
    keep = np.array([item in set(saved) for item in possible])
    assert saved == [item for item, retained in zip(possible, keep) if retained]
    assert all((position, 0) in coordinates for position in range(25))

    # Exercise the actual adapter with distinguishable synthetic column values.
    features = np.arange(1, 1 + 2 * sum(keep), dtype=np.float32).reshape(2, -1)
    tensor, target_slot, reproduced = tensorize(features, keep, target, raw_channels)
    assert target_slot == 0 and reproduced == mapping
    positions, columns = np.asarray(coordinates).T
    np.testing.assert_array_equal(tensor[:, positions, columns], features)
    structural = np.ones(tensor.shape[1:], dtype=bool)
    structural[positions, columns] = False
    assert np.count_nonzero(tensor[:, structural]) == 0


def audit(tag, sweep, counts, locked_sha, adapter):
    record = read_json(f"recent_forecaster_{tag}.json")
    assert record["final_result_sha256"] == locked_sha
    assert set(record["tasks"]) == set(TASKS) and tuple(record["seed_ids"]) == SEEDS
    target_only = tag.endswith("_target_only")
    policy = "target_only" if target_only else "fixed"
    assert record.get("policy", policy) == policy
    saved_path = project_path(f"recent_forecaster_{tag}_errors.npz")
    with np.load(saved_path, allow_pickle=False) as saved:
        expected = {f"{t}_phase{p}_seed{s}" for t in TASKS for p in PHASES for s in SEEDS}
        assert set(saved.files) == expected
        for task in TASKS:
            result = record["tasks"][task]
            rows = {(row["phase"], row["seed"]): row for row in result["rows"]}
            assert len(result["rows"]) == 12 and set(rows) == {(p, s) for p in PHASES for s in SEEDS}
            errors = np.stack([[saved[f"{task}_phase{p}_seed{s}"] for s in SEEDS] for p in PHASES])
            assert errors.shape == (4, 3, 601, 33)
            assert np.isfinite(errors).all() and (errors >= 0).all()
            ridge = np.stack([
                sweep[f"{task}_p{p}_{'target_only' if target_only else 'b4_fixed'}"] for p in PHASES
            ])
            for p in PHASES:
                count = counts[p]
                for s in SEEDS:
                    row = rows[p, s]
                    check_metrics(row, errors[p, s], f"{tag}/{task}/{p}/{s}")
                    check_metrics(row["ridge"], ridge[p], f"{tag}/{task}/{p}/{s}/ridge")
                    assert row["target_reads"] == count["evaluation_target_reads"]
                    assert row["evaluation_reads"] == (
                        row["target_reads"] if target_only else 630 * 33 * 4
                    )
                    assert row["scored_reads"] == (
                        count["scored_target_reads"] if target_only else 601 * 33 * 4
                    )
                    history = np.array(row["inner_history"])
                    epoch = int(history.argmin()) + 1
                    assert 1 <= epoch <= len(history) <= 30 and np.isfinite(history).all()
                    assert row["selected_epochs"] == epoch and row["inner_mse"] == history[epoch - 1]
                    assert len(history) == min(30, epoch + 5)
                    for split in ("inner_mapping", "outer_mapping"):
                        assert row[split] == rows[p, 0][split]
                        if s == 0:
                            check_mapping(row[split], 1 if target_only else 48, adapter)
                phase = result["phase_means"][p]
                assert phase["phase"] == p
                check_metrics(phase, errors[p].mean(axis=0, dtype=np.float64), f"{tag}/{task}/{p}")
                check_metrics(phase["ridge"], ridge[p], f"{tag}/{task}/{p}/ridge")
            pooled = errors.mean(axis=(0, 1), dtype=np.float64)
            ridge_pooled = ridge.mean(axis=0, dtype=np.float64)
            check_metrics(result["mean_seed_error"], pooled, f"{tag}/{task}")
            check_metrics(result["ridge"], ridge_pooled, f"{tag}/{task}/ridge")
            seed_means = errors.mean(axis=(0, 2, 3), dtype=np.float64)
            require_close(result["seed_nmae"], seed_means, f"{tag}/{task}/seed means")
            require_close(result["seed_nmae_sd"], np.std(seed_means, ddof=1), f"{tag}/{task}/seed SD")
            delta = pooled - ridge_pooled
            require_close(result["difference"]["delta_nmae"], delta.mean(), f"{tag}/{task}/delta")
            for b in (24, 48):
                expected = block_interval(delta, sweep[f"{task}_target_times"] - 1, b)
                require_close(result["difference"]["block95"][str(b)], expected, f"{tag}/{task}/{b}h")
            print(f"{tag} {task}: nMAE={pooled.mean():.6f}, Ridge={ridge_pooled.mean():.6f}, "
                  f"delta={delta.mean():+.6f}, seed SD={np.std(seed_means, ddof=1):.6f}, "
                  f"epochs={min(row['selected_epochs'] for row in rows.values())}-"
                  f"{max(row['selected_epochs'] for row in rows.values())}; 12 arrays checked")


def audit_summary(sweep):
    summary = read_json("recent_forecaster_comparison.json")
    for task in TASKS:
        clock = sweep[f"{task}_target_times"] - 1
        ridge_delta = None
        for model in ("Ridge", "SOFTS", "TimeMixer"):
            result = summary["tasks"][task]["heads"][model]
            pooled = {}
            phase_metrics = {}
            by_seed = {}
            for policy in ("fixed", "target_only"):
                if model == "Ridge":
                    key = "b4_fixed" if policy == "fixed" else "target_only"
                    phases = np.stack([sweep[f"{task}_p{p}_{key}"] for p in PHASES])
                else:
                    tag = model if policy == "fixed" else f"{model}_target_only"
                    with np.load(project_path(f"recent_forecaster_{tag}_errors.npz"), allow_pickle=False) as saved:
                        errors = np.stack([[saved[f"{task}_phase{p}_seed{s}"] for s in SEEDS] for p in PHASES])
                    phases = errors.mean(axis=1, dtype=np.float64)
                    by_seed[policy] = errors.mean(axis=(0, 2, 3), dtype=np.float64)
                for p in PHASES:
                    check_metrics(result["phase_metrics"][policy][p], phases[p], f"{task}/{model}/{policy}/{p}")
                phase_metrics[policy] = np.stack((phases.mean(axis=(1, 2)), np.quantile(phases.mean(axis=1), 0.9, axis=1)))
                pooled[policy] = phases.mean(axis=0, dtype=np.float64)
                check_metrics(result[policy], pooled[policy], f"{task}/{model}/{policy}")
            delta = pooled["fixed"] - pooled["target_only"]
            require_close(result["difference"]["delta_nmae"], delta.mean(), f"{task}/{model}/aux")
            cell_delta = delta.mean(axis=0)
            require_close(result["cell_mean_changes"], cell_delta, f"{task}/{model}/cell difference")
            assert result["cells_with_higher_error"] == int((cell_delta > 0).sum())
            phase_difference = phase_metrics["fixed"] - phase_metrics["target_only"]
            require_close(result["phase_mean_changes"], phase_difference[0], f"{task}/{model}/phase mean")
            # Source differences subtract two separately rounded float32 P90 values.
            np.testing.assert_allclose(result["phase_p90_changes"], phase_difference[1], atol=6e-7,
                                       rtol=0, err_msg=f"{task}/{model}/phase P90")
            p90_delta = np.quantile(pooled["fixed"].mean(axis=0), 0.9) - np.quantile(pooled["target_only"].mean(axis=0), 0.9)
            require_close(result["p90_difference"]["delta_p90"], p90_delta, f"{task}/{model}/pooled P90")
            relative = 100 * delta.mean() / pooled["target_only"].mean()
            np.testing.assert_allclose(result["relative_change_percent"], relative, atol=3e-5, rtol=0)
            for b in (24, 48):
                require_close(result["difference"]["block95"][str(b)], block_interval(delta, clock, b),
                              f"{task}/{model}/aux/{b}h")
                interval = p90_interval(pooled["fixed"], pooled["target_only"], clock, b)
                require_close(result["p90_difference"]["block95"][str(b)], interval, f"{task}/{model}/P90/{b}h")
            if model == "Ridge":
                ridge_delta = delta
                continue
            seed_change = by_seed["fixed"] - by_seed["target_only"]
            require_close(result["per_seed_paired_change"], seed_change, f"{task}/{model}/aux by seed")
            gain_difference = delta - ridge_delta
            gain = result["gain_difference_from_ridge"]
            require_close(gain["estimate"], gain_difference.mean(), f"{task}/{model}/gain difference")
            for b in (24, 48):
                require_close(gain["block95"][str(b)], block_interval(gain_difference, clock, b),
                              f"{task}/{model}/gain difference/{b}h")
        print(f"{task}: cross-policy summary and paired intervals checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--summary", action="store_true", help="check the completed cross-policy summary")
    args = parser.parse_args()
    if not (args.tags or args.summary):
        parser.error("provide completed run tags or --summary")
    records = read_json("acquisition_development_phases.json")["results"]
    counts = {row["phase"]: row for row in records if row["budget"] == 4 and row["policy"] == "fixed"}
    locked_sha = hashlib.sha256((project_path("acquisition_final_holdout.json")).read_bytes()).hexdigest()
    with np.load(project_path("acquisition_development_budget_sweep.npz"), allow_pickle=False) as sweep:
        adapter = load_adapter()
        for tag in args.tags:
            audit(tag, sweep, counts, locked_sha, adapter)
        if args.summary:
            audit_summary(sweep)


if __name__ == "__main__":
    main()
