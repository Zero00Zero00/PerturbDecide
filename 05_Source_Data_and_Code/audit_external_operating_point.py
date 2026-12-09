"""Revision diagnostics on the original RPE1/HepG2 split and queues."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import step10_5_algorithm_transport as transport
import step10_k562_phase1_defense as phase1
import step3b_replogle_replay as replay

POLICIES = ("A6", "A6-ntc-floor", "A4-cov", "A4-cov-ntc-floor", "Equal")
FLOOR = "A6-ntc-floor"
BUDGETS = (4, 8, 16, 32)


def pooled_reference(treatment, control, nt, nc, weights):
    """Arm-specific cell weighting within the original paired capture support."""
    keep = np.isfinite(treatment) & np.isfinite(control)
    nt, nc = nt * keep, nc * keep
    treatment, control = np.nan_to_num(treatment), np.nan_to_num(control)
    total_t, total_c = weights @ nt, weights @ nc
    mu_t, mu_c = (weights @ (nt * treatment)) / total_t, (weights @ (nc * control)) / total_c
    count = weights @ keep.astype(float)
    residual = (
        nt[None, :, :] * (treatment[None, :, :] - mu_t[:, None, :]) / total_t[:, None, :]
        - nc[None, :, :] * (control[None, :, :] - mu_c[:, None, :]) / total_c[:, None, :]
    )
    variance = (weights[:, :, None] * residual**2).sum(axis=1) * count / (count - 1)
    return mu_t - mu_c, variance


def summarize(screen_name, lock, out_dir, evidence, snapshots):
    tasks, scale = evidence["plan"]
    screen, blocks, arms, retained, boot = evidence["ref"]
    keep = [i for i, (m, t) in enumerate(tasks) if np.isfinite(
        arms[t]["SDI"][m] - arms[replay.NTC]["SDI"][m]
    ).sum() >= lock["split"]["minimum_R_blocks"]]
    tasks = [tasks[i] for i in keep]
    nblocks = len(screen.block_names)
    ntc_counts = np.bincount(screen.block_ids[retained[replay.NTC]], minlength=nblocks)[blocks]
    nt = np.array([
        np.bincount(screen.block_ids[retained[t]], minlength=nblocks)[blocks] for _, t in tasks
    ]).T
    nc = np.broadcast_to(ntc_counts[:, None], nt.shape)
    treatment = np.array([arms[t]["SDI"][m] for m, t in tasks]).T
    control = np.array([arms[replay.NTC]["SDI"][m] for m, t in tasks]).T
    weights = np.vstack([np.ones(len(blocks)), boot])
    matched = replay.reference_stats(treatment - control, weights)
    pooled = pooled_reference(treatment, control, nt, nc, weights)
    out, transitions = [], []
    for label, states, (r, v) in (
        ("original", snapshots[0], matched),
        ("scale_1", snapshots[1], matched),
        ("pooled_R", snapshots[0], pooled),
    ):
        slots = {(s["policy"], s["budget_packets"]): s for s in states}
        actions = {}
        risks = {}
        for key, s in slots.items():
            tau, action, pred = (np.asarray(s[k])[keep] for k in ("tau", "action", "prediction"))
            actions[key] = action
            risks[key] = replay.risk_metrics(pred, action, tau, r, v, lock["replay"], lock["verification"])["risk"]
        initial = np.bincount(actions["A6", 0], minlength=3)
        for comparator in ("A6", "A4-cov", "A4-cov-ntc-floor", "Equal", "B0"):
            differences = []
            for b in BUDGETS:
                left = FLOOR, b
                right = ("A6", 0) if comparator == "B0" else (comparator, b)
                task_delta = risks[left] - risks[right]
                differences.append(task_delta.mean(axis=1))
                if comparator == "A6":
                    for first in range(3):
                        for second in range(3):
                            mask = (actions[right] == first) & (actions[left] == second)
                            transitions.append(dict(screen=screen_name, specification=label, budget=b,
                                from_action=first, to_action=second, n=int(mask.sum()),
                                contribution=float(task_delta[0, mask].sum() / len(tasks))))
            for budget, delta in zip((*BUDGETS, "mean"), (*differences, np.mean(differences, axis=0))):
                interval = replay.interval(delta[1:], 0.95)
                out.append(dict(screen=screen_name, specification=label, comparator=comparator,
                    budget=budget, estimate=delta[0], lo=interval[0], hi=interval[1],
                    n_tasks=len(tasks), n_draws=int(np.isfinite(delta[1:]).sum()),
                    planning_scale=1.0 if label == "scale_1" else scale,
                    initial_within=initial[0], initial_outside=initial[1], initial_defer=initial[2]))
    for stem, records in (("contrasts", out), ("transitions", transitions)):
        path = out_dir / f"{screen_name.lower()}_{stem}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    audit = dict(screen=screen_name, reference_blocks=[str(screen.block_names[i]) for i in blocks],
                 R_treatment_cells=nt.T.tolist(), R_control_cells=ntc_counts.tolist(),
                 planning_pilot_arm_blocks=evidence["pilot_arm_blocks"],
                 original_32_round_paths=evidence["original_paths"],
                 scale_1_32_round_paths=evidence["scale_1_paths"],
                 paired_blocks=[int(x) for x in np.isfinite(treatment-control).sum(axis=0)],
                 reference_mean_median_abs_shift=float(np.median(np.abs(matched[0][0]-pooled[0][0]))),
                 reference_mean_max_abs_shift=float(np.max(np.abs(matched[0][0]-pooled[0][0]))),
                 ref_by_task=[dict(module=m,target=t, matched_mean=float(matched[0][0,i]),
                                   pooled_mean=float(pooled[0][0,i])) for i,(m,t) in enumerate(tasks)],
                 pilot_ntc_by_module=evidence["pilot_ntc"],
                 eight_packet_ntc_by_policy=evidence["eight_packet_ntc"])
    (out_dir / f"{screen_name.lower()}_weights.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-name", choices=("RPE1", "HepG2"), required=True)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--lock", type=Path, default=Path(__file__).parent / "source_data" / "step10_5_algorithm_transport_lock.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    original_joint, original_verify, original_prepare = phase1.replay_joint_wt_ext, replay.verify, replay.prepare_scenario
    evidence, snapshots = {}, []

    def prepare(screen, entries, pilot, *extra):
        result = original_prepare(screen, entries, pilot, *extra)
        if entries[:2] == ("SDI", "Layer_B"):
            panels, _, control_n = entries[2:]
            eligible_modules = {m["panel"]: m["arms"] for m in result[0]}
            evidence["pilot_arm_blocks"] = {
                m: {arm: replay.counts_by_block(screen, pilot[m][arm][
                    :(control_n if arm == replay.NTC else extra[-1]["replay"]["pilot_treatment"])
                ]) for arm in eligible_modules[m]} for m in panels
            }
            evidence["pilot_ntc"] = {
                m: replay.counts_by_block(screen, pilot[m][replay.NTC][:control_n]) for m in panels
            }
        return result

    def joint(screen, modules, policies, calibration, scores, rows, queue, lock):
        original = original_joint(screen, modules, policies, calibration, scores, rows, queue, lock)
        if not snapshots:
            tasks = [(m["panel"], t) for m in modules for t in m["arms"][1:]]
            evidence["plan"] = tasks, calibration["scale"]
            evidence["eight_packet_ntc"] = {
                s["policy"]: [x["cells_by_block"] for x in s["purchases"] if x["arm"] == replay.NTC]
                for s in original[0] if s["budget_packets"] == 8 and s["policy"] in ("A6", FLOOR)
            }
            snapshots.extend((original[0], original_joint(
                screen, modules, POLICIES, {**calibration, "scale": 1.0}, scores, rows, queue, lock
            )[0]))
            evidence["original_paths"], evidence["scale_1_paths"] = (
                {s["policy"]: s["purchases"] for s in states if s["budget_packets"] == 32}
                for states in snapshots
            )
        return original

    def verify(screen, blocks, *extra):
        result = original_verify(screen, blocks, *extra)
        arms, retained, weights, _ = result
        evidence["ref"] = screen, blocks, arms, retained, weights
        return result

    replay.prepare_scenario, phase1.replay_joint_wt_ext, replay.verify = prepare, joint, verify
    try:
        transport.run(args)
    finally:
        replay.prepare_scenario, phase1.replay_joint_wt_ext, replay.verify = original_prepare, original_joint, original_verify
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    summarize(args.screen_name, lock, args.out_dir, evidence, snapshots)


if __name__ == "__main__":
    main()
