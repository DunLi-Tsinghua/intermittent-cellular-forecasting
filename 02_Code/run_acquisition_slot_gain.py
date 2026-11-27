"""Development-only error diagnostics and a budget-four auxiliary slot experiment."""

from project_paths import project_path, DATA_PATH

import json
from pathlib import Path

import numpy as np

from run_acquisition_phases import metrics, paired_metrics
from run_acquisition_robust_ridge import predict_ridge, prepare_ridge, support
from run_low_budget import TARGET, TARGET_INTERVAL, WARMUP, calibrate, features, load_panel, replay


TARGETS = (TARGET, "LTE_DL PRB Utilizing Rate(%)")
BUDGET = 4
ALPHA = 1
MIN_AGE_GAP = .02
MIN_GAIN = .005
MIN_HOURS = 24


def evaluate(panel, elapsed, target, phase, order, relevance, train, valid, choose_aux=None, *, budget=BUDGET, allocate=None):
    held, age, observed = replay(panel, elapsed[:len(panel)], target, TARGET_INTERVAL, budget, "fixed", order,
                                 relevance, phase=phase, choose_aux=choose_aux, allocate=allocate)
    train_x = features(held, age, observed, target, train)
    valid_x = features(held, age, observed, target, valid)
    truth = panel[valid + 1, :, target]
    fit = prepare_ridge(train_x, valid_x, panel[train + 1, :, target].ravel(), support(observed, target, train))
    prediction, _ = predict_ridge(fit, ALPHA)
    error = np.abs(prediction.reshape(truth.shape) - truth)
    assert np.isfinite(error).all()
    return error, held[:, :, target], age[:, :, target], observed


def grouped(error, group, levels):
    return [{"group": int(i), "windows": int((group == i).sum()), "nmae": float(error[group == i].mean())}
            for i in range(levels) if (group == i).any()]


def state_budget_comparison(b4, b8, groups, clock):
    baseline, delta = np.asarray(b4), np.asarray(b8) - np.asarray(b4)
    mask = np.asarray(groups)[..., None] == np.arange(3)
    # Pool phases and cells within each hour, keeping each hour together for inference.
    total = (delta[..., None] * mask).sum(axis=(0, 2))
    count = mask.sum(axis=(0, 2))
    reference = (baseline[..., None] * mask).sum(axis=(0, 2))
    differences = total.sum(0) / count.sum(0)
    intervals, contrasts = {}, {}
    for block in (24, 48):
        contiguous = np.flatnonzero(clock[block - 1:] - clock[: 1 - block] == block - 1)
        rng = np.random.default_rng(17)
        starts = rng.choice(contiguous, (4000, int(np.ceil(len(clock) / block))))
        hours = (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :len(clock)]
        draws = total[hours].sum(axis=1) / count[hours].sum(axis=1)
        intervals[str(block)] = np.quantile(draws, [.025, .975], axis=0).T.tolist()
        contrasts[str(block)] = np.quantile(draws[:, 2] - draws[:, 0], [.025, .975]).tolist()
    records = []
    for k in range(3):
        records.append(dict(group=k, windows_with_phases=int(count[:, k].sum()), delta_nmae=float(differences[k]),
                            relative_delta_pct=float(100 * total[:, k].sum() / reference[:, k].sum()),
                            phase_deltas=[float(d[m].mean()) for d, m in zip(delta, mask[..., k])],
                            block95={n: v[k] for n, v in intervals.items()}))
    return dict(alpha=ALPHA, groups=records, high_minus_low_delta=float(differences[2] - differences[0]),
                high_minus_low_block95=contrasts)


def slot_selector(order, target, phase, cutpoints, choices):
    def choose(segment_hour, slots, last, age):
        picks = np.searchsorted(cutpoints, last[:, target])
        target_age = (segment_hour - phase) % TARGET_INTERVAL
        alternative = choices[target_age, picks]
        alternative = np.where(age[:, target] >= 0, alternative, -1)
        base = np.broadcast_to(order[:slots], (len(last), slots)).copy()
        base[:, -1] = np.where(alternative >= 0, alternative, base[:, -1])
        return base

    return choose


def diagnose(data, target_name):
    raw, times, target, dev_end, reserved = load_panel(data, development_only=True, target_name=target_name)
    train_end = 2 * dev_end // 3
    seed_fit_end = 3 * train_end // 5
    reset = np.r_[True, np.diff(times) != np.timedelta64(1, "h")]
    ticks = np.arange(dev_end)
    elapsed = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
    candidate = ticks[:-1]
    origins = candidate[(elapsed[candidate] >= WARMUP + TARGET_INTERVAL - 1) & ~reset[candidate + 1]]
    train = origins[origins + 1 < train_end]
    valid = origins[origins >= train_end]
    clock = times[valid].astype("datetime64[h]").astype(np.int64)
    panel, relevance, order, scale = calibrate(raw, reset, target, train_end)

    phases, reference, high_budget, states = [], [], [], []
    for phase in range(TARGET_INTERVAL):
        err, last, age, _ = evaluate(panel, elapsed, target, phase, order, relevance, train, valid)
        cuts = np.quantile(last[train - 1], [1/3, 2/3])
        state = np.searchsorted(cuts, last[valid - 1])
        age_here = age[valid]
        age_gap = float(err[age_here >= 2].mean() - err[age_here == 0].mean())
        phases.append(dict(phase=phase, age=grouped(err, age_here, 4), prior_target_state=grouped(err, state, 3),
                           prior_target_cutpoints_z=cuts.tolist(), old_minus_fresh_nmae=age_gap))
        reference.append(err)
        larger, _, _, observed = evaluate(panel, elapsed, target, phase, order, relevance, train, valid, budget=8)
        assert (observed[valid].sum(axis=2) == 8).all()
        high_budget.append(larger)
        states.append(state)
    gate_hits = sum(p["old_minus_fresh_nmae"] >= MIN_AGE_GAP for p in phases)
    report = dict(target=target_name, reserved_hours=reserved, development_hours=dev_end, fitting_hours=train_end,
                  discovery_fitting_hours=seed_fit_end, target_scale=float(scale), evaluation_origins=len(valid),
                  windows_per_phase=valid.size * panel.shape[1], diagnostic=phases, age_gate_hits=int(gate_hits),
                  state_budget_comparison=state_budget_comparison(reference, high_budget, states, clock))
    return report, (raw, reset, elapsed, target, train, valid, clock, panel, relevance, reference)


def trial(report, context):
    raw, reset, elapsed, target, train, valid, clock, panel, relevance, reference = context
    start, end = report["discovery_fitting_hours"], report["fitting_hours"]
    discovery, early_relevance, order, _ = calibrate(raw[:end], reset[:end], target, start)
    # Keep the catalog fixed. A candidate can replace the last auxiliary read only.
    options = (-1, int(order[4]), int(order[5]))
    inner_train = train[train + 1 < start]
    inner_eval = train[train >= start]
    outcomes = {name: [] for name in ("matched_fixed", "static_replacement", "gain_rule")}
    rules = []
    for phase in range(TARGET_INTERVAL):
        fixed, last, _, _ = evaluate(discovery, elapsed, target, phase, order, early_relevance, inner_train, inner_eval)
        cuts = np.quantile(last[inner_train - 1], [1/3, 2/3])
        bins = np.searchsorted(cuts, last[inner_eval - 1])
        target_age = (elapsed[inner_eval] - phase) % TARGET_INTERVAL
        option_errors = [fixed]
        for alternative in options[1:]:
            choose = slot_selector(order, target, phase, cuts, np.full((4, 3), alternative))
            errors, *_ = evaluate(discovery, elapsed, target, phase, order, early_relevance, inner_train, inner_eval, choose)
            option_errors.append(errors)
        static = options[int(np.argmin([errors.mean() for errors in option_errors]))]
        decisions = np.full((4, 3), -1)
        for a in range(4):
            for b in range(3):
                mask = (target_age[:, None] == a) & (bins == b)
                if np.count_nonzero(mask.any(axis=1)) < MIN_HOURS:
                    continue
                means = [errors[mask].mean() for errors in option_errors]
                best = int(np.argmin(means))
                if means[0] - means[best] >= MIN_GAIN:
                    decisions[a, b] = options[best]

        # Thresholds are transferred from the early fit to the outer panel's scaling.
        early = raw[:start, :, target]
        outer = raw[:end, :, target]
        outer_cuts = (early.mean() + cuts * early.std() - outer.mean()) / outer.std()
        selectors = {
            "matched_fixed": None,
            "static_replacement": slot_selector(order, target, phase, outer_cuts, np.full((4, 3), static)),
            "gain_rule": slot_selector(order, target, phase, outer_cuts, decisions),
        }
        replacements = {}
        for label, choose in selectors.items():
            error, _, _, observed = evaluate(panel, elapsed, target, phase, order, relevance, train, valid, choose)
            assert int(observed[valid].sum()) == error.size * BUDGET
            outcomes[label].append(error)
            replacements[label] = metrics(error)
        rules.append(dict(phase=phase, static_counter_index=static, chosen_counter_indices=decisions.tolist(),
                          outcomes=replacements))

    outcomes["strong_fixed"] = reference
    averages = {name: metrics(np.mean(errors, axis=0)) for name, errors in outcomes.items()}
    comparisons = {}
    for label in ("strong_fixed", "matched_fixed", "static_replacement"):
        differences = [a - b for a, b in zip(outcomes["gain_rule"], outcomes[label])]
        comparisons[label] = dict(phases=[float(d.mean()) for d in differences],
                                  phase_mean=paired_metrics(np.mean(differences, axis=0), clock))
    main = comparisons["strong_fixed"]
    passes = (main["phase_mean"]["delta_nmae"] <= -MIN_GAIN
              and all(v[1] < 0 for v in main["phase_mean"]["block95"].values())
              and sum(d < 0 for d in main["phases"]) >= 3
              and averages["gain_rule"]["cell_p90_nmae"] <= averages["strong_fixed"]["cell_p90_nmae"])
    return dict(candidate_counter_indices=list(options[1:]), option_minus_one="fixed last auxiliary", rules=rules,
                phase_mean_metrics=averages, gain_rule_comparisons=comparisons, passes_gate=bool(passes))


def main():
    root = Path(__file__).resolve().parents[1]
    data = DATA_PATH
    inputs = [diagnose(data, target) for target in TARGETS]
    gate = all(report["age_gate_hits"] >= 3 for report, _ in inputs)
    for report, context in inputs:
        print(f"{report['target']}: age gate {report['age_gate_hits']}/4", flush=True)
        if gate:
            report["single_slot_trial"] = trial(report, context)
            print(report["single_slot_trial"]["phase_mean_metrics"], flush=True)
    result = dict(budget=BUDGET, alpha=ALPHA, diagnosis_age_gap=MIN_AGE_GAP, minimum_nmae_gain=MIN_GAIN,
                  minimum_training_hours=MIN_HOURS, trial_started=bool(gate), targets=[record for record, _ in inputs])
    (project_path("acquisition_development_slot_gain.json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                                 encoding="utf-8")


if __name__ == "__main__":
    main()
