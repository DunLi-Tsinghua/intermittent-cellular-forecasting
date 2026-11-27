"""Summarize saved development Ridge errors by target age at the forecast origin."""
import json

import numpy as np
import pandas as pd

from project_paths import DATA_PATH, project_path
from run_low_budget import TARGET_INTERVAL, WARMUP


def main():
    stem = "acquisition_development_budget_sweep"
    sweep = json.loads(project_path(stem + ".json").read_text(encoding="utf-8"))
    protocol = sweep["protocol"]
    phases = protocol["phases"]
    assert phases == list(range(TARGET_INTERVAL))

    with np.load(project_path(stem + ".npz"), allow_pickle=False) as saved:
        cells = saved["throughput_p0_target_only"].shape[1]
        dev_hours = protocol["development_hours"]
        # The segment clock restarts after each interruption in the recorded panel.
        time = pd.read_csv(DATA_PATH, usecols=["Time"], nrows=dev_hours * cells)["Time"]
        timestamps = time.to_numpy().reshape(dev_hours, cells)
        assert np.all(timestamps == timestamps[:, :1])
        hours = pd.to_datetime(timestamps[:, 0].astype(str), format="%Y%m%d%H%M%S")
        hours = hours.to_numpy(dtype="datetime64[h]").astype(np.int64)
        assert np.all(np.diff(hours) > 0)
        ticks = np.arange(dev_hours)
        reset = np.r_[True, np.diff(hours) != 1]
        elapsed = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
        origins = ticks[:-1][
            (ticks[:-1] >= protocol["fit_hours"])
            & (elapsed[:-1] >= WARMUP + TARGET_INTERVAL - 1)
            & ~reset[1:]
        ]
        age = (elapsed[origins][None, :] - np.asarray(phases)[:, None]) % TARGET_INTERVAL
        assert np.all(np.sort(age, axis=0) == np.arange(TARGET_INTERVAL)[:, None])
        age_groups = [(str(h), age == h) for h in range(TARGET_INTERVAL)]
        age_groups.append((f"1-{TARGET_INTERVAL - 1}", age > 0))

        print("task,age_hours,cell_origin_pairs,target_only_nmae,fixed4_nmae,paired_delta,relative_change_pct")
        for task, summary in sweep["tasks"].items():
            np.testing.assert_array_equal(hours[origins + 1], saved[f"{task}_target_times"])
            baseline = np.stack([saved[f"{task}_p{p}_target_only"] for p in phases])
            fixed = np.stack([saved[f"{task}_p{p}_b4_fixed"] for p in phases])
            assert baseline.shape == fixed.shape == (len(phases), len(origins), cells)
            fixed_record = next(row for row in summary["phase_mean_metrics"]
                                if row["budget"] == 4 and row["policy"] == "fixed")
            np.testing.assert_allclose(baseline.mean(dtype=np.float64), summary["baseline"]["nmae"])
            np.testing.assert_allclose(fixed.mean(dtype=np.float64), fixed_record["nmae"])
            for label, selected in age_groups:
                target_error = baseline[selected].mean(dtype=np.float64)
                policy_error = fixed[selected].mean(dtype=np.float64)
                pairs = int(selected.sum()) * cells
                delta = policy_error - target_error
                print(f"{task},{label},{pairs},{target_error:.8f},{policy_error:.8f},"
                      f"{delta:.8f},{100 * delta / target_error:.4f}")


if __name__ == "__main__":
    main()
