"""Exercise acquisition and Ridge on generated data without operator telemetry."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "02_Code"))
from run_low_budget import calibrate, features, replay
from run_acquisition_robust_ridge import (
    predict_ridge, prepare_ridge, scheduled_target_only, support,
)


def main():
    rng = np.random.default_rng(23)
    hours, cells, channels, fit_end = 240, 8, 10, 160
    raw = rng.normal(size=(hours, cells, channels))
    for t in range(1, hours):
        raw[t] += .65 * raw[t - 1]
        raw[t, :, 0] += .4 * raw[t - 1, :, 1]
    reset = np.zeros(hours, dtype=bool)
    reset[0] = True
    elapsed = np.arange(hours)
    target = 0
    panel, relevance, rank, scale = calibrate(raw, reset, target, fit_end)
    train = np.arange(27, fit_end - 1)
    valid = np.arange(fit_end, hours - 1)
    y = panel[train + 1, :, target].ravel()
    truth = panel[valid + 1, :, target]
    for phase in range(4):
        held, ages, mask = replay(panel, elapsed, target, 4, 4, "fixed", rank, relevance, phase=phase)
        base, base_age, base_mask = scheduled_target_only(panel, target, elapsed, phase)
        assert np.array_equal(mask[:, :, target], base_mask[:, :, 0])
        assert np.all(mask.sum(axis=2) == 4)
        errors = []
        for values, age, observed, index in ((held, ages, mask, target), (base, base_age, base_mask, 0)):
            fit = prepare_ridge(features(values, age, observed, index, train),
                                features(values, age, observed, index, valid),
                                y, support(observed, index, train))
            pred, _ = predict_ridge(fit, 1)
            assert np.isfinite(pred).all()
            errors.append(np.abs(pred.reshape(truth.shape) - truth).mean() * scale)
        print(f"phase={phase}: generated-data MAE fixed={errors[0]:.4f}, target-only={errors[1]:.4f}")
    print("Synthetic replay and Ridge checks passed. These values are not paper results.")


if __name__ == "__main__":
    main()
