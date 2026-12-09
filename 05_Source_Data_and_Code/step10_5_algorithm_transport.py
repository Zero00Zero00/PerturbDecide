#!/usr/bin/env python3
"""Step 10.5: Pre-registered zero-tuned frozen algorithm transport on independent Perturb-seq screens."""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

import step3b_replogle_replay as r3b
import step3c_a6_guarded_diagnostic as s3c
import step10_k562_phase1_defense as s10


def assert_stage_partition(screen, split, fit_rows, pilot_rows, acquire_rows, r_retained_dict):
    """Assert strict block membership and zero cell-row leakage across I_fit, I_pilot, A, and R."""
    r_rows = np.unique(np.concatenate([v for v in r_retained_dict.values() if len(v)]))
    checks = {
        "I_fit": (fit_rows, split["I_fit"]),
        "I_pilot": (pilot_rows, split["I_pilot"]),
        "A": (acquire_rows, split["A"]),
        "R": (r_rows, split["R"]),
    }
    sets = {}
    for stage, (rows, blocks) in checks.items():
        if len(rows) and not np.isin(screen.block_ids[rows], blocks).all():
            raise ValueError(f"Stage membership violation in {stage}")
        sets[stage] = set(rows.tolist())
    stages = list(sets)
    for i, s1 in enumerate(stages):
        for s2 in stages[i + 1:]:
            if sets[s1] & sets[s2]:
                raise ValueError(f"Cross-stage row overlap detected between {s1} and {s2}")
    return {k: int(len(v)) for k, v in sets.items()}


def precheck_r_eligibility(scenarios, arms, blocks, lock):
    """Enforce eligibility gate >= 72/96 BEFORE scoring any risk differences."""
    minimum_r = lock["split"]["minimum_R_blocks"]
    gate = int(lock["pre_registration"]["minimum_verified_tasks_gate"])
    eligibility = {}
    for scale in r3b.SCALES:
        key = f"{scale}/Layer_B"
        tasks = scenarios[key]["tasks"]
        eligible = []
        attrition = Counter()
        for j, (panel, target) in enumerate(tasks):
            if panel not in arms[r3b.NTC][scale]:
                attrition["missing_local_program_genes"] += 1
                continue
            contrasts = arms[target][scale][panel] - arms[r3b.NTC][scale][panel]
            if int(np.isfinite(contrasts).sum()) < minimum_r:
                attrition["fewer_than_minimum_paired_R_blocks"] += 1
                continue
            eligible.append(j)
        eligibility[scale] = {
            "n_locked_tasks": len(tasks),
            "n_verified_tasks": len(eligible),
            "evaluable": len(eligible) >= gate,
            "attrition": dict(attrition),
        }
    return eligibility


def summarize_b4_to_32(screen_name, mode_name, scenarios, arms, blocks, boot_weights, lock):
    """Compute exact paired-bootstrap summary across nonzero budgets B in {4, 8, 16, 32}."""
    minimum = lock["split"]["minimum_R_blocks"]
    verification = lock["verification"]
    pre = lock["pre_registration"]
    nonzero = tuple(pre["nonzero_budgets"])
    hypotheses = pre["primary_hypotheses"]
    sec_pairs = [tuple(x) for x in pre["secondary_contrasts"]]
    all_contrasts = [(k, v[0], v[1]) for k, v in hypotheses.items()] + [
        ("secondary", left, right) for left, right in sec_pairs
    ]

    policy_rows = []
    contrast_rows = []
    exhaustion_events = []

    for scale in r3b.SCALES:
        key = f"{scale}/Layer_B"
        sc = scenarios[key]
        tasks = sc["tasks"]
        score_name = "I_calibrated_log_module_score" if scale == "SDI" else "log1p_CPM"
        is_primary = (
            screen_name == pre["primary_screen"]
            and mode_name == pre["primary_mode"]
            and score_name == pre["primary_score"]
        )
        eligible, estimates = [], []
        for j, (panel, target) in enumerate(tasks):
            if panel not in arms[r3b.NTC][scale]:
                continue
            contrasts = arms[target][scale][panel] - arms[r3b.NTC][scale][panel]
            if int(np.isfinite(contrasts).sum()) < minimum:
                continue
            eligible.append(j)
            estimates.append(contrasts)

        if not eligible:
            continue

        matrix = np.asarray(estimates).T
        point_r, point_v = r3b.reference_stats(matrix, np.ones(len(blocks)))
        bootstrap_r, bootstrap_v = r3b.reference_stats(matrix, boot_weights)
        boot_valid = np.isfinite(bootstrap_r).all(axis=1)
        n_boot_valid = int(boot_valid.sum())

        per_policy = {}
        for pol in s10.ALL_POLICIES_EXT:
            pt_risks, bs_risks = [], []
            pt_mses, bs_mses = [], []
            ntc_cells_list = []
            for b in nonzero:
                snap = next(s for s in sc["snapshots"] if s["policy"] == pol and s["budget_packets"] == b)
                if snap["spent_packets"] < b:
                    exhaustion_events.append({
                        "mode": mode_name, "normalization": scale, "policy": pol,
                        "budget_packets": b, "spent_packets": snap["spent_packets"],
                    })
                p = np.asarray(snap["prediction"])[eligible]
                action = np.asarray(snap["action"])[eligible]
                tau = np.asarray(snap["tau"])[eligible]
                pt = r3b.risk_metrics(p, action, tau, point_r, point_v, lock["replay"], verification)
                pt_risks.append(float(pt["risk"].mean()))
                pt_mses.append(float(pt["corrected_mse"].mean()))
                ntc_cells_list.append(int(snap["A_ntc_retained"]))
                if n_boot_valid > 0:
                    bs = r3b.risk_metrics(p, action, tau, bootstrap_r[boot_valid], bootstrap_v[boot_valid],
                                          lock["replay"], verification)
                    bs_risks.append(bs["risk"].mean(axis=1))
                    bs_mses.append(bs["corrected_mse"].mean(axis=1))

            mean_pt_risk = float(np.mean(pt_risks))
            mean_pt_mse = float(np.mean(pt_mses))
            mean_bs_risk = np.mean(np.stack(bs_risks, axis=0), axis=0) if n_boot_valid > 0 else np.empty(0)
            mean_bs_mse = np.mean(np.stack(bs_mses, axis=0), axis=0) if n_boot_valid > 0 else np.empty(0)
            ci_risk = r3b.interval(mean_bs_risk, verification["confidence"]) if n_boot_valid > 0 else None
            ci_risk = ci_risk or [None, None]
            per_policy[pol] = {
                "pt_risk": mean_pt_risk, "bs_risk": mean_bs_risk,
                "pt_mse": mean_pt_mse, "bs_mse": mean_bs_mse,
                "pt_risk_by_b": dict(zip(nonzero, pt_risks)),
            }
            policy_rows.append({
                "screen": screen_name,
                "is_primary_analysis": is_primary,
                "mode": mode_name,
                "normalization": scale,
                "score_name": score_name,
                "policy": pol,
                "n_verified_tasks": len(eligible),
                "bootstrap_complete_draws": n_boot_valid,
                "mean_risk_B4_to_32": round(mean_pt_risk, 8),
                "ci95_low": round(ci_risk[0], 8) if ci_risk[0] is not None else None,
                "ci95_high": round(ci_risk[1], 8) if ci_risk[1] is not None else None,
                "mean_corrected_mse_B4_to_32": round(mean_pt_mse, 8),
                "mean_ntc_cells_B4_to_32": round(float(np.mean(ntc_cells_list)), 2),
                "ntc_cells_by_B": "/".join(str(x) for x in ntc_cells_list),
            })

        tol = verification["tie_tolerance"]
        for hyp, left, right in all_contrasts:
            l_rec, r_rec = per_policy[left], per_policy[right]
            delta_r = l_rec["pt_risk"] - r_rec["pt_risk"]
            delta_m = l_rec["pt_mse"] - r_rec["pt_mse"]
            ci_r = (r3b.interval(l_rec["bs_risk"] - r_rec["bs_risk"], verification["confidence"])
                    if n_boot_valid > 0 else None) or [None, None]
            ci_m = (r3b.interval(l_rec["bs_mse"] - r_rec["bs_mse"], verification["confidence"])
                    if n_boot_valid > 0 else None) or [None, None]
            b_wins = sum(1 for b in nonzero if l_rec["pt_risk_by_b"][b] - r_rec["pt_risk_by_b"][b] < -tol)
            b_losses = sum(1 for b in nonzero if l_rec["pt_risk_by_b"][b] - r_rec["pt_risk_by_b"][b] > tol)
            b_ties = len(nonzero) - b_wins - b_losses
            is_primary_hyp = is_primary and hyp in hypotheses
            contrast_rows.append({
                "screen": screen_name,
                "is_primary_hypothesis": is_primary_hyp,
                "mode": mode_name,
                "normalization": scale,
                "score_name": score_name,
                "hypothesis": hyp,
                "contrast": f"{left} - {right}",
                "left": left,
                "right": right,
                "n_verified_tasks": len(eligible),
                "bootstrap_complete_draws": n_boot_valid,
                "delta_mean_risk_B4_to_32": round(delta_r, 8),
                "ci95_low": round(ci_r[0], 8) if ci_r[0] is not None else None,
                "ci95_high": round(ci_r[1], 8) if ci_r[1] is not None else None,
                "inference_available": ci_r[0] is not None,
                "budget_win_tie_loss": f"{b_wins}/{b_ties}/{b_losses}",
                "delta_mean_corrected_mse_B4_to_32": round(delta_m, 8),
                "mse_ci95_low": round(ci_m[0], 8) if ci_m[0] is not None else None,
                "mse_ci95_high": round(ci_m[1], 8) if ci_m[1] is not None else None,
            })

    return policy_rows, contrast_rows, exhaustion_events


def run(args):
    t0 = time.monotonic()
    lock_bytes = args.lock.read_bytes()
    lock = json.loads(lock_bytes)
    lock_sha = hashlib.sha256(lock_bytes).hexdigest()
    pre = lock["pre_registration"]
    if args.screen_name not in pre["screen_seeds"]:
        raise ValueError(f"Unknown screen_name: {args.screen_name}")
    primary = r3b.input_path(args.h5ad)
    expected_name = pre["expected_basenames"][args.screen_name]
    if primary.name != expected_name:
        raise ValueError(f"Input file {primary.name} does not match expected {expected_name} for {args.screen_name}")

    seed = int(pre["screen_seeds"][args.screen_name])
    lock["seed"] = seed

    args.out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.screen_name.lower()
    receipt_path = args.out_dir / f"step10_5_{slug}_one_shot_receipt.json"
    code_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(r3b.__file__), Path(s3c.__file__), Path(s10.__file__))
    }
    stat = primary.stat()
    # Exclusive lock receipt created BEFORE opening HDF5 matrix to guarantee one-shot execution
    with receipt_path.open("x", encoding="utf-8") as fh:
        json.dump({
            "protocol": lock["protocol"],
            "lock_sha256": lock_sha,
            "code_sha256": code_hashes,
            "screen_name": args.screen_name,
            "seed": seed,
            "input_path": str(primary),
            "input_bytes": stat.st_size,
            "input_mtime_ns": stat.st_mtime_ns,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, fh, indent=2)
        fh.write("\n")

    seeds = iter(np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(16))

    with h5py.File(primary, "r", rdcc_nbytes=128 * 1024**2) as handle:
        screen = r3b.Screen(handle, lock)
        split = r3b.split_blocks(screen, lock, next(seeds))
        screen.read_targets(split["I_fit"])
        screen.split_ntc(next(seeds))
        fit, n_candidates = r3b.fit_sample(screen, split["I_fit"], lock, next(seeds))
        if not len(fit[r3b.NTC]):
            raise ValueError("No I_fit NTC cells after deterministic pseudo-control split")
        screen.count_sources(fit[r3b.NTC][:200])
        fit_rows = r3b.joined_rows(fit)
        raw_fit = screen.read(fit_rows)
        programs, targets = r3b.learn_programs(screen, fit, fit_rows, raw_fit, lock)
        fit_scores, fit_diag, fit_valid = r3b.score(screen, raw_fit, programs, lock, diagonal=True)
        del raw_fit

        replay_cfg = lock["replay"]
        directional = [key for key in programs if key != "Z"]
        families = {
            "Layer_B": (directional, targets, replay_cfg["pilot_ntc_scarce"]),
            "directional_scarce_NTC": (directional[:1], targets, replay_cfg["pilot_ntc_scarce"]),
            "high_NTC": (directional[:1], targets, replay_cfg["pilot_ntc_high"]),
            "zero_sum": (["Z"], targets, replay_cfg["pilot_ntc_scarce"]),
            "NTC_vs_NTC": (directional[:1], [r3b.PSEUDO], replay_cfg["pilot_ntc_high"]),
        }
        pool_targets = [r3b.NTC, r3b.PSEUDO, *targets]
        caps = dict.fromkeys(pool_targets, replay_cfg["pilot_treatment"] * len(directional))
        caps[r3b.NTC] = max(replay_cfg["pilot_ntc_scarce"] * len(directional), replay_cfg["pilot_ntc_high"])
        caps[r3b.PSEUDO] = replay_cfg["pilot_ntc_high"]
        pilot = screen.sample(split["I_pilot"], pool_targets,
                              {name: 2 * cap for name, cap in caps.items()}, next(seeds), False)
        pilot_rows = r3b.joined_rows(pilot)
        pilot_scores, pilot_valid = r3b.score_rows(screen, pilot_rows, programs, lock)
        pilot = r3b.retained_groups(pilot, pilot_rows, pilot_valid)
        b_pilot = r3b.panel_streams(pilot, directional, next(seeds))
        a_pilot = r3b.panel_streams(pilot, ["single"], next(seeds))["single"]

        scenarios_m1, states_m1 = {}, {}
        for scale in r3b.SCALES:
            for family, (panels, labels, n_ntc) in families.items():
                key = f"{scale}/{family}"
                pilot_streams = b_pilot if family == "Layer_B" else dict.fromkeys(panels, a_pilot)
                modules, tasks, used, attrition = r3b.prepare_scenario(
                    screen, (scale, family, panels, labels, n_ntc), pilot_streams,
                    fit_scores, fit_diag, fit_rows, fit, fit_valid,
                    pilot_scores, pilot_rows, lock)
                if family in ("high_NTC", "NTC_vs_NTC"):
                    scarce = states_m1[f"{scale}/directional_scarce_NTC"]
                    if not scarce and modules:
                        modules, tasks, used = [], [], np.empty(0, dtype=int)
                    for module in modules:
                        module["tau"] = scarce[0]["tau"]
                calibration = r3b.calibrate(modules, replay_cfg, family)
                scenarios_m1[key] = {
                    "normalization": scale, "family": family, "tasks": tasks,
                    "calibration": calibration, "I_attrition": attrition,
                }
                states_m1[key] = modules

        max_cells = max(replay_cfg["budget_packets"]) * replay_cfg["packet_cells"]
        a_groups = screen.sample(split["A"], pool_targets,
                                 dict.fromkeys(pool_targets, max_cells * len(directional)), next(seeds), False)
        acquire_rows = r3b.joined_rows(a_groups)
        a_scores, a_valid = r3b.score_rows(screen, acquire_rows, programs, lock)
        a_groups = r3b.retained_groups(a_groups, acquire_rows, a_valid)
        b_acq = r3b.panel_streams(a_groups, directional, next(seeds))
        a_joint = r3b.panel_streams(a_groups, ["single"], next(seeds))["single"]

        ledger = s10.audit_disjoint_ledger(b_pilot, b_acq)

        layerb_m1, layerb_m2 = {}, {}
        for scale in r3b.SCALES:
            key = f"{scale}/Layer_B"
            mods1 = []
            for m in states_m1[key]:
                m_copy = dict(m)
                m_copy["streams"] = [b_acq[m["panel"]][arm] for arm in m["arms"]]
                mods1.append(m_copy)
            snaps1, _ = s10.replay_disjoint_ext(screen, mods1, s10.ALL_POLICIES_EXT, scenarios_m1[key]["calibration"],
                                                a_scores[scale], acquire_rows, lock)
            layerb_m1[key] = {
                "normalization": scale, "family": "Layer_B",
                "tasks": scenarios_m1[key]["tasks"],
                "calibration": scenarios_m1[key]["calibration"],
                "snapshots": snaps1,
            }
            mods2 = [dict(m) for m in states_m1[key]]
            snaps2, _ = s10.replay_joint_wt_ext(screen, mods2, s10.ALL_POLICIES_EXT, scenarios_m1[key]["calibration"],
                                                a_scores[scale], acquire_rows, a_joint, lock)
            layerb_m2[key] = {
                "normalization": scale, "family": "Layer_B",
                "tasks": scenarios_m1[key]["tasks"],
                "calibration": scenarios_m1[key]["calibration"],
                "snapshots": snaps2,
            }

        frozen_targets = sorted({target for sc in scenarios_m1.values() for _, target in sc["tasks"]})
        arms, retained, boot, r_zero_depth = r3b.verify(screen, split["R"], programs, frozen_targets, lock, next(seeds))
        stage_counts = assert_stage_partition(screen, split, fit_rows, pilot_rows, acquire_rows, retained)
        eligibility_by_scale = precheck_r_eligibility(layerb_m2, arms, split["R"], lock)

        input_meta = r3b.source_summary(screen, primary)
        block_counts = {k: int(len(v)) for k, v in split.items()}
        tau_summary = {scale: {m["panel"]: round(float(m["tau"]), 6) for m in states_m1[f"{scale}/Layer_B"]} for scale in r3b.SCALES}
        cal_summary = {scale: scenarios_m1[f"{scale}/Layer_B"]["calibration"] for scale in r3b.SCALES}

        primary_evaluable = eligibility_by_scale["SDI"]["evaluable"]
        if not primary_evaluable:
            qa_out = {
                "protocol": lock["protocol"],
                "lock_sha256": lock_sha,
                "code_sha256": code_hashes,
                "screen_name": args.screen_name,
                "seed": seed,
                "prior_access_disclosure": pre["prior_access_disclosure"][args.screen_name],
                "input": input_meta,
                "block_split_counts": block_counts,
                "stage_unique_cell_counts": stage_counts,
                "I_fit_candidate_targets": n_candidates,
                "I_fit_qualified_targets": len(targets),
                "frozen_local_targets": targets,
                "frozen_local_programs": {k: {"anchor": v["anchor"], "n_genes": len(v["genes"])} for k, v in programs.items()},
                "calibration": cal_summary,
                "taus": tau_summary,
                "eligibility": {
                    "minimum_verified_tasks_gate": int(pre["minimum_verified_tasks_gate"]),
                    "by_scale": eligibility_by_scale,
                    "evaluable": False,
                    "status": "not_evaluable",
                    "note": "Stopped before evaluating or emitting risk differences because n_verified_tasks < 72.",
                },
                "disjoint_cell_ledger": ledger,
                "R_zero_depth_cells": r_zero_depth,
                "elapsed_seconds": round(time.monotonic() - t0, 3),
            }
            r3b.write_json(args.out_dir / f"step10_5_{slug}_results.json", qa_out)
            print(f"Step 10.5 {args.screen_name} stopped at gate | status=not_evaluable verified={eligibility_by_scale['SDI']['n_verified_tasks']}/{eligibility_by_scale['SDI']['n_locked_tasks']}")
            return

        scored_m2, curve_m2 = r3b.evaluate(screen, "whole_transcriptome_joint", split["R"], layerb_m2, arms, retained, boot, lock)
        scored_m1, curve_m1 = r3b.evaluate(screen, "disjoint_sliced", split["R"], layerb_m1, arms, retained, boot, lock)

        pol_m2, con_m2, exh_m2 = summarize_b4_to_32(args.screen_name, "whole_transcriptome_joint", layerb_m2, arms, split["R"], boot, lock)
        pol_m1, con_m1, exh_m1 = summarize_b4_to_32(args.screen_name, "disjoint_sliced", layerb_m1, arms, split["R"], boot, lock)

    full_curve = curve_m2 + curve_m1
    by_key = {(r["domain"], r["normalization"], r["policy"], r["budget_packets"]): r for r in full_curve}
    for r in full_curve:
        ref_cov = by_key[(r["domain"], r["normalization"], "A4-cov", r["budget_packets"])]
        ref_floor = by_key[(r["domain"], r["normalization"], "A4-cov-ntc-floor", r["budget_packets"])]
        r["delta_risk_vs_A4_cov"] = round(r["risk"] - ref_cov["risk"], 8)
        r["delta_risk_vs_A4_cov_ntc_floor"] = round(r["risk"] - ref_floor["risk"], 8)

    contrast_rows = s10.extract_focal_contrasts("whole_transcriptome_joint", scored_m2) + s10.extract_focal_contrasts("disjoint_sliced", scored_m1)
    summary_policies = pol_m2 + pol_m1
    summary_contrasts = con_m2 + con_m1
    exhaustion_events = exh_m2 + exh_m1

    curve_fields = [
        "domain", "normalization", "family", "policy", "budget_packets", "spent_packets",
        "A_retained", "A_ntc_retained", "A_blocks", "n_locked_tasks", "n_verified_tasks",
        "R_retained", "R_blocks", "defer_rate", "risk", "risk_ci_low", "risk_ci_high",
        "risk_plugin", "corrected_mse", "delta_risk_vs_A4_cov", "delta_risk_vs_A4_cov_ntc_floor",
    ]
    with (args.out_dir / f"step10_5_{slug}_budget_curve.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=curve_fields)
        w.writeheader()
        w.writerows(full_curve)

    contrast_fields = [
        "mode", "normalization", "score_name", "budget_packets", "contrast", "left", "right",
        "delta_risk", "ci95_low", "ci95_high", "win", "tie", "loss", "delta_corrected_mse",
    ]
    with (args.out_dir / f"step10_5_{slug}_contrasts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=contrast_fields)
        w.writeheader()
        w.writerows(contrast_rows)

    sum_pol_fields = [
        "screen", "is_primary_analysis", "mode", "normalization", "score_name", "policy", "n_verified_tasks",
        "bootstrap_complete_draws", "mean_risk_B4_to_32", "ci95_low", "ci95_high",
        "mean_corrected_mse_B4_to_32", "mean_ntc_cells_B4_to_32", "ntc_cells_by_B",
    ]
    with (args.out_dir / f"step10_5_{slug}_policy_B4_to_32.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sum_pol_fields)
        w.writeheader()
        w.writerows(summary_policies)

    sum_con_fields = [
        "screen", "is_primary_hypothesis", "mode", "normalization", "score_name", "hypothesis", "contrast",
        "left", "right", "n_verified_tasks", "bootstrap_complete_draws", "delta_mean_risk_B4_to_32",
        "ci95_low", "ci95_high", "inference_available", "budget_win_tie_loss",
        "delta_mean_corrected_mse_B4_to_32", "mse_ci95_low", "mse_ci95_high",
    ]
    with (args.out_dir / f"step10_5_{slug}_summary_B4_to_32.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sum_con_fields)
        w.writeheader()
        w.writerows(summary_contrasts)

    out = {
        "protocol": lock["protocol"],
        "lock_sha256": lock_sha,
        "code_sha256": code_hashes,
        "screen_name": args.screen_name,
        "seed": seed,
        "prior_access_disclosure": pre["prior_access_disclosure"][args.screen_name],
        "input": input_meta,
        "block_split_counts": block_counts,
        "stage_unique_cell_counts": stage_counts,
        "I_fit_candidate_targets": n_candidates,
        "I_fit_qualified_targets": len(targets),
        "frozen_local_targets": targets,
        "frozen_local_programs": {k: {"anchor": v["anchor"], "n_genes": len(v["genes"])} for k, v in programs.items()},
        "calibration": cal_summary,
        "taus": tau_summary,
        "eligibility": {
            "minimum_verified_tasks_gate": int(pre["minimum_verified_tasks_gate"]),
            "by_scale": eligibility_by_scale,
            "evaluable": True,
            "status": "evaluable",
        },
        "budget_exhaustion_events": exhaustion_events,
        "disjoint_cell_ledger": ledger,
        "R_zero_depth_cells": r_zero_depth,
        "summary_B4_to_32_policies": summary_policies,
        "summary_B4_to_32_contrasts": summary_contrasts,
        "verification": {
            "whole_transcriptome_joint": {k: {"comparisons": v["comparisons"], "scored": v["scored"]} for k, v in scored_m2.items()},
            "disjoint_sliced": {k: {"comparisons": v["comparisons"], "scored": v["scored"]} for k, v in scored_m1.items()},
        },
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }
    r3b.write_json(args.out_dir / f"step10_5_{slug}_results.json", out)
    n_ver = eligibility_by_scale["SDI"]["n_verified_tasks"]
    n_loc = eligibility_by_scale["SDI"]["n_locked_tasks"]
    print(f"Step 10.5 {args.screen_name} finished in {out['elapsed_seconds']:.2f}s | status=evaluable verified={n_ver}/{n_loc} exhaustion={len(exhaustion_events)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen-name", required=True, choices=["RPE1", "HepG2"])
    p.add_argument("--h5ad", required=True)
    p.add_argument("--lock", type=Path, default=Path(__file__).with_name("step10_5_algorithm_transport_lock.json"))
    p.add_argument("--out-dir", type=Path, required=True)
    run(p.parse_args())
