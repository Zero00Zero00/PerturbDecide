"""Verify Figure 5 and Table S14 from the packaged derived Step 10.5 state."""

import csv
from itertools import combinations
import json
from math import factorial
from pathlib import Path

import numpy as np

from step3b_replogle_replay import interval, losses, positive_probability, reference_stats, risk_metrics

DATA = Path(__file__).resolve().parent / "source_data"
BUDGETS = (4, 8, 16, 32)
FLOOR = "A6-ntc-floor"
ACTIONS = ("Within", "Outside", "Defer")


def read_csv(name, screen):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["screen"] == screen]


def component_contributions(base, floor, tau, risk_by_action, config):
    """Average marginal changes across all replacement orders of four components."""
    indices = tuple(range(4))
    subsets = [s for k in range(5) for s in combinations(indices, k)]
    hybrid_risks = {}
    for subset in subsets:
        values = base.copy()
        values[:, subset] = floor[:, subset]
        t_mean, c_mean, t_var, c_var = values.T
        probability = positive_probability(t_mean - c_mean, t_var + c_var, tau)
        action = np.argmin(losses(probability, config), axis=0)
        hybrid_risks[subset] = risk_by_action[action, np.arange(len(tau))]
    result = []
    for component in indices:
        total = np.zeros(len(tau))
        for subset in subsets:
            if component in subset:
                continue
            updated = tuple(sorted((*subset, component)))
            weight = factorial(len(subset)) * factorial(3 - len(subset)) / factorial(4)
            total += weight * (hybrid_risks[updated] - hybrid_risks[subset])
        result.append(total)
    return np.asarray(result)


def verify_screen(screen, protocol):
    cfg, ver = protocol["replay"], protocol["verification"]
    path = DATA / f"step10_5_{screen.lower()}_joint_derived_state.npz"
    with np.load(path, allow_pickle=False) as state:
        r_blocks, weights = state["R_blocks"], state["weights"]
        sdi = {k[4:]: state[k] for k in state.files if k.startswith("SDI_")}
    if weights.shape != (399, 22) or not np.all(weights.sum(axis=1) == len(r_blocks)):
        raise ValueError("Unexpected R block draws")
    matrix = sdi["R_matrix"]
    expected = 96 if screen == "RPE1" else 92
    if matrix.shape != (22, expected) or not sdi["eligible"].all():
        raise ValueError("Unexpected task shape or eligibility")
    r, v = reference_stats(matrix, np.ones(len(r_blocks)))
    br, bv = reference_stats(matrix, weights)
    if not np.isfinite(br).all():
        raise ValueError("Unexpected incomplete draw")
    by_key = {(policy, int(b)): i for i, (policy, b) in
              enumerate(zip(sdi["policy"], sdi["budget"]))}
    predictions, actions, taus = (sdi[k] for k in ("prediction", "action", "tau"))
    point = [risk_metrics(p, a, tau, r, v, cfg, ver)["risk"]
             for p, a, tau in zip(predictions, actions, taus)]
    draws = [risk_metrics(p, a, tau, br, bv, cfg, ver)["risk"].mean(axis=1)
             for p, a, tau in zip(predictions, actions, taus)]
    b0 = by_key[FLOOR, 0]
    for (policy, b), idx in by_key.items():
        if b == 0:
            np.testing.assert_array_equal(actions[idx], actions[b0])
            np.testing.assert_array_equal(draws[idx], draws[b0])

    rows = read_csv("Figure5_paired_comparisons.csv", screen)
    assert len(rows) == 15
    for row in rows:
        comparator, budget = row["comparator"], row["budget"]
        budgets = BUDGETS if budget == "mean" else (int(budget),)
        points, paired = [], []
        for b in budgets:
            i = by_key[FLOOR, b]
            j = b0 if comparator == "B0" else by_key[comparator, b]
            points.append(point[i].mean() - point[j].mean())
            paired.append(draws[i] - draws[j])
        observed = [np.mean(points), *interval(np.mean(paired, axis=0), ver["confidence"])]
        archive = [float(row[k]) for k in ("estimate", "ci95_low", "ci95_high")]
        # The historical H1b archive reports the averaged endpoint to eight decimals.
        tolerance = 5e-8 if budget == "mean" and comparator == "A4-cov-ntc-floor" else 1e-12
        np.testing.assert_allclose(observed, archive, rtol=0, atol=tolerance)

    trans = read_csv("Figure5_action_transitions.csv", screen)
    parts = read_csv("Table_S14_floor_risk_components.csv", screen)
    for b in BUDGETS:
        i, j = by_key[FLOOR, b], by_key["A6", b]
        current, original = actions[i], actions[j]
        delta = point[i] - point[j]
        for row in (x for x in trans if int(x["budget"]) == b):
            subset = ((original == ACTIONS.index(row["action_A6"])) &
                      (current == ACTIONS.index(row["action_floor"])))
            assert int(subset.sum()) == int(row["n_transition"])
            np.testing.assert_allclose(np.where(subset, delta, 0).mean(),
                                       float(row["contribution"]), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(taus[i], taus[j])
        risk_by_action = np.asarray([risk_metrics(predictions[i], np.full(expected, action),
                                                  taus[i], r, v, cfg, ver)["risk"]
                                     for action in range(3)])
        contribution = component_contributions(sdi["components"][j], sdi["components"][i],
                                               taus[i], risk_by_action, cfg)
        np.testing.assert_allclose(contribution.sum(axis=0), delta, rtol=0, atol=1e-12)
        row = next(x for x in parts if int(x["budget"]) == b)
        expected_parts = [float(row[k]) for k in ("T_mean", "C_mean", "T_var", "C_var")]
        np.testing.assert_allclose(contribution.mean(axis=1), expected_parts, rtol=0, atol=1e-12)
    print(f"{screen}: {expected} tasks, 399 paired draws, Figure 5 and Table S14 verified.")


if __name__ == "__main__":
    protocol = json.loads((DATA / "step10_5_algorithm_transport_lock.json").read_text(encoding="utf-8"))
    for screen_name in ("RPE1", "HepG2"):
        verify_screen(screen_name, protocol)
