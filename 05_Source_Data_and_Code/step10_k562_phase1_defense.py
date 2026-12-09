#!/usr/bin/env python3
"""Phase 1 (Step 10.1-10.3): Whole-transcriptome joint update, low-depth drift, and A4-cov-ntc-floor ablation."""

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

import step3b_replogle_replay as r3b
import step3c_a6_guarded_diagnostic as s3c


ALL_POLICIES_EXT = (
    "A6",
    "A6-ntc-floor",
    "A6-eb",
    "A6-eb-floor",
    "A4-cov",
    "A4-cov-ntc-floor",
    "A4-diag",
    "Equal",
)

FOCAL_CONTRASTS = (
    ("A6-ntc-floor", "A4-cov-ntc-floor"),
    ("A6-eb-floor", "A4-cov-ntc-floor"),
    ("A4-cov-ntc-floor", "A4-cov"),
    ("A6-eb", "A6"),
    ("A6-eb", "A4-cov"),
    ("A6-ntc-floor", "A6"),
    ("A6-ntc-floor", "A4-cov"),
    ("A6-eb-floor", "A6"),
    ("A6-eb-floor", "A4-cov"),
    ("A6", "A4-cov"),
)


def audit_disjoint_ledger(b_pilot, b_acq):
    """Verify pairwise cell-ID disjointness across M1-M4 streams and between I_pilot and A."""
    def _inspect(streams_map):
        panels = sorted(streams_map)
        per_mod_cells = {}
        per_mod_arms = {}
        all_ids = []
        for p in panels:
            vals = [rows for rows in streams_map[p].values() if len(rows)]
            ids = np.concatenate(vals) if vals else np.empty(0, dtype=int)
            per_mod_cells[p] = int(len(ids))
            per_mod_arms[p] = {arm: int(len(rows)) for arm, rows in streams_map[p].items()}
            if len(ids):
                all_ids.append(ids)
        cat = np.concatenate(all_ids) if all_ids else np.empty(0, dtype=int)
        unique_total = int(len(np.unique(cat)))
        sum_total = int(sum(per_mod_cells.values()))
        max_overlap = 0
        pair_overlaps = {}
        for i, p1 in enumerate(panels):
            v1 = [rows for rows in streams_map[p1].values() if len(rows)]
            s1 = set(np.concatenate(v1).tolist()) if v1 else set()
            for p2 in panels[i + 1:]:
                v2 = [rows for rows in streams_map[p2].values() if len(rows)]
                s2 = set(np.concatenate(v2).tolist()) if v2 else set()
                ov = len(s1 & s2)
                max_overlap = max(max_overlap, ov)
                pair_overlaps[f"{p1}_vs_{p2}"] = int(ov)
        return {
            "modules": panels,
            "cells_per_module": per_mod_cells,
            "sum_allocated_cells": sum_total,
            "unique_physical_cells": unique_total,
            "within_stage_duplicates": int(sum_total - unique_total),
            "max_pairwise_module_overlap": int(max_overlap),
            "pairwise_module_overlaps": pair_overlaps,
            "ntc_cells_per_module": {p: per_mod_arms[p].get(r3b.NTC, 0) for p in panels},
        }, set(cat.tolist())

    p_info, p_set = _inspect(b_pilot)
    a_info, a_set = _inspect(b_acq)
    return {
        "I_pilot_disjoint_streams": p_info,
        "A_disjoint_streams": a_info,
        "cross_stage_I_pilot_vs_A_overlap": int(len(p_set & a_set)),
    }


def priority_guarded_ext(module, counts, means, arm, packet, policy, scale, cfg, nodes, weights, prior=None):
    """Wrap Step 3C priority scoring to support A4-cov-ntc-floor alongside all existing policies."""
    base_pol = "A4-cov" if policy == "A4-cov-ntc-floor" else policy
    return s3c.priority_guarded(module, counts, means, arm, packet, base_pol, scale, cfg, nodes, weights, prior)


def replay_disjoint_ext(screen, modules, policies, calibration, acq_scores, acq_rows, lock):
    """Mode 1 (disjoint_sliced) replay across all 8 policies, preserving Step 3C exact logic."""
    cfg = lock["replay"]
    scale = calibration["scale"]
    packet = cfg["packet_cells"]
    nodes, weights = np.polynomial.hermite.hermgauss(cfg["quadrature_nodes"])
    weights /= np.sqrt(np.pi)
    priors = s3c.init_eb_priors(modules, scale) if modules else []
    snapshots = []
    for policy in policies:
        counts = [m["counts"].copy() for m in modules]
        means = [m["means"].copy() for m in modules]
        offsets = [np.zeros_like(m["counts"]) for m in modules]
        n_arms = max((len(m["arms"]) for m in modules), default=0)
        order = [(i, j) for j in range(n_arms) for i, m in enumerate(modules) if j < len(m["arms"])]
        purchases = []
        acquisition = Counter()
        controls = 0
        for budget in cfg["budget_packets"]:
            while len(purchases) < budget:
                candidates = [
                    (i, j) for i, j in order
                    if offsets[i][j] + packet <= len(modules[i]["streams"][j])
                ]
                if not candidates:
                    break
                if policy in ("A6-ntc-floor", "A6-eb-floor", "A4-cov-ntc-floor"):
                    under_ntc = [
                        (i, 0) for i, m in enumerate(modules)
                        if (i, 0) in candidates
                        and counts[i][0] < math.ceil(math.sqrt(max(1, len(m["arms"]) - 1)) * float(np.median(counts[i][1:])))
                    ]
                    active_candidates = under_ntc if under_ntc else candidates
                else:
                    active_candidates = candidates

                if policy == "Equal":
                    i, j = min(active_candidates, key=lambda pair: offsets[pair[0]][pair[1]])
                elif policy == "A6":
                    i, j = max(
                        active_candidates,
                        key=lambda pair: priority_guarded_ext(
                            modules[pair[0]], counts[pair[0]], means[pair[0]], pair[1], packet,
                            policy, scale, cfg, nodes, weights
                        )[0],
                    )
                else:
                    i, j = max(
                        active_candidates,
                        key=lambda pair: priority_guarded_ext(
                            modules[pair[0]], counts[pair[0]], means[pair[0]], pair[1], packet,
                            policy, scale, cfg, nodes, weights, priors[pair[0]]
                        ),
                    )
                module = modules[i]
                start = offsets[i][j]
                picked = module["streams"][j][start:start + packet]
                observed = acq_scores[module["panel"]][np.searchsorted(acq_rows, picked)]
                means[i][j] = (means[i][j] * counts[i][j] + observed.sum()) / (counts[i][j] + packet)
                counts[i][j] += packet
                offsets[i][j] += packet
                by_block = r3b.counts_by_block(screen, picked)
                acquisition.update(by_block)
                controls += packet if j == 0 else 0
                purchases.append({"module": module["panel"], "arm": module["arms"][j], "cells_by_block": by_block})

            predictions, actions, final_taus = [], [], []
            for m, c, u in zip(modules, counts, means):
                p, v = r3b.estimate(u, c, m["cov"])
                prob = r3b.positive_probability(p, v * scale**2, m["tau"])
                predictions.extend(p.tolist())
                actions.extend(np.argmin(r3b.losses(prob, cfg), axis=0).tolist())
                final_taus.extend([m["tau"]] * len(p))
            snapshots.append({
                "policy": policy,
                "budget_packets": budget,
                "spent_packets": len(purchases),
                "A_retained": len(purchases) * packet,
                "A_ntc_retained": controls,
                "A_by_block": dict(sorted(acquisition.items())),
                "purchases": purchases.copy(),
                "prediction": predictions,
                "action": actions,
                "tau": final_taus,
            })
    return snapshots, priors


def replay_joint_wt_ext(screen, modules, policies, calibration, acq_scores, acq_rows, a_joint, lock):
    """Mode 2 (whole_transcriptome_joint): 1 physical 8-cell arm packet updates all modules simultaneously."""
    cfg = lock["replay"]
    scale = calibration["scale"]
    packet = cfg["packet_cells"]
    nodes, weights = np.polynomial.hermite.hermgauss(cfg["quadrature_nodes"])
    weights /= np.sqrt(np.pi)
    priors = s3c.init_eb_priors(modules, scale) if modules else []

    # Unified arm roster preserving Module 0 order (NTC at index 0, then targets)
    arm_names = []
    for m in modules:
        for arm in m["arms"]:
            if arm not in arm_names:
                arm_names.append(arm)
    arm_idx_in_mod = [{arm: idx for idx, arm in enumerate(m["arms"])} for m in modules]

    snapshots = []
    for policy in policies:
        counts = [m["counts"].copy() for m in modules]
        means = [m["means"].copy() for m in modules]
        offsets = {arm: 0 for arm in arm_names}
        purchases = []
        acquisition = Counter()
        controls = 0
        for budget in cfg["budget_packets"]:
            while len(purchases) < budget:
                candidates = [
                    arm for arm in arm_names
                    if offsets[arm] + packet <= len(a_joint[arm])
                ]
                if not candidates:
                    break

                if policy in ("A6-ntc-floor", "A6-eb-floor", "A4-cov-ntc-floor") and r3b.NTC in candidates:
                    needs_ntc = any(
                        counts[i][0] < math.ceil(math.sqrt(max(1, len(m["arms"]) - 1)) * float(np.median(counts[i][1:])))
                        for i, m in enumerate(modules)
                    )
                    active_candidates = [r3b.NTC] if needs_ntc else candidates
                else:
                    active_candidates = candidates

                if policy == "Equal":
                    chosen = min(active_candidates, key=lambda arm: offsets[arm])
                else:
                    def _score_arm(arm):
                        primary_sum = 0.0
                        a4_sum = 0.0
                        for i, m in enumerate(modules):
                            j = arm_idx_in_mod[i].get(arm)
                            if j is None:
                                continue
                            g1, g2 = priority_guarded_ext(
                                m, counts[i], means[i], j, packet, policy, scale, cfg, nodes, weights, priors[i]
                            )
                            primary_sum += g1
                            a4_sum += g2
                        return primary_sum if policy == "A6" else (primary_sum, a4_sum)

                    chosen = max(active_candidates, key=_score_arm)

                start = offsets[chosen]
                picked = a_joint[chosen][start:start + packet]
                row_idx = np.searchsorted(acq_rows, picked)
                for i, m in enumerate(modules):
                    j = arm_idx_in_mod[i].get(chosen)
                    if j is None:
                        continue
                    observed = acq_scores[m["panel"]][row_idx]
                    means[i][j] = (means[i][j] * counts[i][j] + observed.sum()) / (counts[i][j] + packet)
                    counts[i][j] += packet
                offsets[chosen] += packet
                by_block = r3b.counts_by_block(screen, picked)
                acquisition.update(by_block)
                controls += packet if chosen == r3b.NTC else 0
                purchases.append({"module": "ALL_WT", "arm": chosen, "cells_by_block": by_block})

            predictions, actions, final_taus = [], [], []
            for m, c, u in zip(modules, counts, means):
                p, v = r3b.estimate(u, c, m["cov"])
                prob = r3b.positive_probability(p, v * scale**2, m["tau"])
                predictions.extend(p.tolist())
                actions.extend(np.argmin(r3b.losses(prob, cfg), axis=0).tolist())
                final_taus.extend([m["tau"]] * len(p))
            snapshots.append({
                "policy": policy,
                "budget_packets": budget,
                "spent_packets": len(purchases),
                "A_retained": len(purchases) * packet,
                "A_ntc_retained": controls,
                "A_by_block": dict(sorted(acquisition.items())),
                "purchases": purchases.copy(),
                "prediction": predictions,
                "action": actions,
                "tau": final_taus,
            })
    return snapshots, priors


def low_depth_drift_audit(screen, pilot, programs, modules_sdi, lock, seed_val):
    """Step 10.2: Paired binomial UMI thinning on I_pilot cells (zero R or A exposure)."""
    pilot_rows = r3b.joined_rows(pilot)
    raw_pilot = screen.read(pilot_rows)
    base_scores, _, base_valid = r3b.score(screen, raw_pilot, programs, lock, diagonal=False)
    base_depths = r3b.row_depth(raw_pilot)
    median_base_umi = float(np.median(base_depths[base_valid]))

    # Identify cell membership for NTC and per-module targets present in pilot
    all_targets = sorted({arm for m in modules_sdi for arm in m["arms"][1:]})
    arm_local = {}
    for arm in [r3b.NTC, *all_targets]:
        rows = pilot[arm]
        idx = np.searchsorted(pilot_rows, rows)
        arm_local[arm] = idx[base_valid[idx]]

    taus = {m["panel"]: m["tau"] for m in modules_sdi}
    mod_targets = {m["panel"]: m["arms"][1:] for m in modules_sdi}
    rng = np.random.default_rng(seed_val)
    fractions = (0.50, 0.25, 0.125)
    drift_rows = []
    raw_int_data = np.rint(raw_pilot.data).astype(np.int64)

    for frac in fractions:
        thinned = raw_pilot.copy()
        thinned.data = rng.binomial(raw_int_data, frac).astype(raw_pilot.dtype)
        thinned.eliminate_zeros()
        thin_scores, _, thin_valid = r3b.score(screen, thinned, programs, lock, diagonal=False)
        thin_depths = r3b.row_depth(thinned)
        median_thin_umi = float(np.median(thin_depths[base_valid & thin_valid]))

        for scale in r3b.SCALES:
            label = "I_calibrated_log_module_score" if scale == "SDI" else "log1p_CPM"
            for m in modules_sdi:
                mod_name = m["panel"]
                ntc_idx = arm_local[r3b.NTC]
                joint_ntc = ntc_idx[thin_valid[ntc_idx]]
                if not len(joint_ntc):
                    continue
                ntc_base = float(base_scores[scale][mod_name][joint_ntc].mean())
                ntc_thin = float(thin_scores[scale][mod_name][joint_ntc].mean())
                ntc_shift = ntc_thin - ntc_base

                contrast_drifts = []
                base_contrasts = []
                for t in mod_targets[mod_name]:
                    t_idx = arm_local[t]
                    joint_t = t_idx[thin_valid[t_idx]]
                    if not len(joint_t):
                        continue
                    c_base = float(base_scores[scale][mod_name][joint_t].mean()) - ntc_base
                    c_thin = float(thin_scores[scale][mod_name][joint_t].mean()) - ntc_thin
                    base_contrasts.append(c_base)
                    contrast_drifts.append(c_thin - c_base)

                if not contrast_drifts:
                    continue
                arr_d = np.asarray(contrast_drifts)
                arr_b = np.asarray(base_contrasts)
                tau_val = taus[mod_name] if scale == "SDI" else None
                mean_signed = float(arr_d.mean())
                mean_abs = float(np.abs(arr_d).mean())
                var_b = float(np.var(arr_b, ddof=1)) if len(arr_b) > 1 else 0.0
                slope = float(np.cov(arr_b + arr_d, arr_b, ddof=1)[0, 1] / var_b) if var_b > 0 else None
                drift_rows.append({
                    "score_name": label,
                    "internal_scale": scale,
                    "thinning_fraction": frac,
                    "median_base_umi": round(median_base_umi, 1),
                    "median_thinned_umi": round(median_thin_umi, 1),
                    "module": mod_name,
                    "n_targets": int(len(arr_d)),
                    "ntc_cells": int(len(joint_ntc)),
                    "tau_SDI": round(tau_val, 6) if tau_val is not None else None,
                    "ntc_mean_shift": round(ntc_shift, 6),
                    "contrast_signed_drift_mean": round(mean_signed, 6),
                    "contrast_abs_drift_mean": round(mean_abs, 6),
                    "signed_drift_over_tau": round(mean_signed / tau_val, 6) if tau_val else None,
                    "abs_signed_drift_over_tau": round(abs(mean_signed) / tau_val, 6) if tau_val else None,
                    "abs_drift_over_tau": round(mean_abs / tau_val, 6) if tau_val else None,
                    "attenuation_slope": round(slope, 4) if slope is not None else None,
                    "zero_depth_dropped_cells": int(base_valid.sum() - (base_valid & thin_valid).sum()),
                })
    return drift_rows


def extract_focal_contrasts(mode_name, scored_dict):
    """Extract directional paired bootstrap comparisons (left minus right, negative favors left)."""
    rows = []
    for scale in r3b.SCALES:
        key = f"{scale}/Layer_B"
        comps = scored_dict[key]["comparisons"]
        lookup = {}
        for item in comps:
            b = item["budget_packets"]
            lookup[(b, item["left"], item["right"])] = (item["metrics"], 1.0)
            lookup[(b, item["right"], item["left"])] = (item["metrics"], -1.0)
        budgets = sorted({item["budget_packets"] for item in comps})
        for b in budgets:
            for left, right in FOCAL_CONTRASTS:
                metrics, sign = lookup[(b, left, right)]
                rk = metrics["risk"]
                ci = rk["ci95"] or [None, None]
                delta = rk["delta"] * sign
                ci_lo = (ci[0] if sign > 0 else -ci[1]) if ci[0] is not None else None
                ci_hi = (ci[1] if sign > 0 else -ci[0]) if ci[1] is not None else None
                win = rk["win"] if sign > 0 else rk["loss"]
                tie = rk["tie"]
                loss = rk["loss"] if sign > 0 else rk["win"]
                rows.append({
                    "mode": mode_name,
                    "normalization": scale,
                    "score_name": "I_calibrated_log_module_score" if scale == "SDI" else "log1p_CPM",
                    "budget_packets": b,
                    "contrast": f"{left} - {right}",
                    "left": left,
                    "right": right,
                    "delta_risk": round(delta, 8),
                    "ci95_low": round(ci_lo, 8) if ci_lo is not None else None,
                    "ci95_high": round(ci_hi, 8) if ci_hi is not None else None,
                    "win": int(win),
                    "tie": int(tie),
                    "loss": int(loss),
                    "delta_corrected_mse": round(metrics["corrected_mse"]["delta"] * sign, 8),
                })
    return rows


def run(args):
    t0 = time.monotonic()
    lock = json.loads(args.lock.read_bytes())
    primary = r3b.input_path(args.h5ad)
    seeds = iter(np.random.default_rng(seed) for seed in np.random.SeedSequence(lock["seed"]).spawn(16))

    with h5py.File(primary, "r", rdcc_nbytes=128 * 1024**2) as handle:
        screen = r3b.Screen(handle, lock)
        split = r3b.split_blocks(screen, lock, next(seeds))
        screen.read_targets(split["I_fit"])
        screen.split_ntc(next(seeds))
        fit, n_candidates = r3b.fit_sample(screen, split["I_fit"], lock, next(seeds))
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

        # Step 10.2: Low-depth UMI thinning audit strictly on I_pilot cells (before reading A or R)
        drift_rows = low_depth_drift_audit(
            screen, pilot, programs, states_m1["SDI/Layer_B"], lock, lock["seed"] + 1002
        )

        # Sample A reservoir exactly identically to Step 3B/3C
        max_cells = max(replay_cfg["budget_packets"]) * replay_cfg["packet_cells"]
        a_groups = screen.sample(split["A"], pool_targets,
                                 dict.fromkeys(pool_targets, max_cells * len(directional)), next(seeds), False)
        acquire_rows = r3b.joined_rows(a_groups)
        a_scores, a_valid = r3b.score_rows(screen, acquire_rows, programs, lock)
        a_groups = r3b.retained_groups(a_groups, acquire_rows, a_valid)
        b_acq = r3b.panel_streams(a_groups, directional, next(seeds))
        a_joint = r3b.panel_streams(a_groups, ["single"], next(seeds))["single"]

        # Step 10.1A: Verify disjoint physical cell-ID ledger
        ledger = audit_disjoint_ledger(b_pilot, b_acq)

        # Mode 1: disjoint_sliced (8 policies) & Mode 2: whole_transcriptome_joint (8 policies)
        layerb_m1, layerb_m2 = {}, {}
        for scale in r3b.SCALES:
            key = f"{scale}/Layer_B"
            # Mode 1
            mods1 = []
            for m in states_m1[key]:
                m_copy = dict(m)
                m_copy["streams"] = [b_acq[m["panel"]][arm] for arm in m["arms"]]
                mods1.append(m_copy)
            snaps1, _ = replay_disjoint_ext(screen, mods1, ALL_POLICIES_EXT, scenarios_m1[key]["calibration"],
                                            a_scores[scale], acquire_rows, lock)
            layerb_m1[key] = {
                "normalization": scale, "family": "Layer_B",
                "tasks": scenarios_m1[key]["tasks"],
                "calibration": scenarios_m1[key]["calibration"],
                "snapshots": snaps1,
            }
            # Mode 2 (starts from identical I_pilot baseline; 1 physical 8-cell arm packet updates all 4 modules)
            mods2 = [dict(m) for m in states_m1[key]]
            snaps2, _ = replay_joint_wt_ext(screen, mods2, ALL_POLICIES_EXT, scenarios_m1[key]["calibration"],
                                            a_scores[scale], acquire_rows, a_joint, lock)
            layerb_m2[key] = {
                "normalization": scale, "family": "Layer_B",
                "tasks": scenarios_m1[key]["tasks"],
                "calibration": scenarios_m1[key]["calibration"],
                "snapshots": snaps2,
            }

        # Freeze exact target roster across all prepared scenarios (matching Step 3C) for RNG/bootstrap parity
        frozen_targets = sorted({target for sc in scenarios_m1.values() for _, target in sc["tasks"]})
        arms, retained, boot, _ = r3b.verify(screen, split["R"], programs, frozen_targets, lock, next(seeds))
        scored_m1, curve_m1 = r3b.evaluate(screen, "disjoint_sliced", split["R"], layerb_m1, arms, retained, boot, lock)
        scored_m2, curve_m2 = r3b.evaluate(screen, "whole_transcriptome_joint", split["R"], layerb_m2, arms, retained, boot, lock)

    # Baseline parity check for Mode 1 vs Step 3C locked JSON (mean and ci95)
    parity = {"checked": False, "ok": None, "max_diff": None}
    if args.baseline_json and args.baseline_json.exists():
        base = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        max_diff = 0.0
        for scale in r3b.SCALES:
            key = f"{scale}/Layer_B"
            base_map = {(x["policy"], x["budget_packets"]): x["metrics"]
                        for x in base["verification"][key]["scored"]}
            cur_map = {(x["policy"], x["budget_packets"]): x["metrics"]
                       for x in scored_m1[key]["scored"]}
            for pol in s3c.ALL_POLICIES:
                for b in replay_cfg["budget_packets"]:
                    for mname in ("risk", "corrected_mse"):
                        diff = abs(base_map[(pol, b)][mname]["mean"] - cur_map[(pol, b)][mname]["mean"])
                        max_diff = max(max_diff, diff)
                        if base_map[(pol, b)][mname]["ci95"] and cur_map[(pol, b)][mname]["ci95"]:
                            for idx in (0, 1):
                                cdiff = abs(base_map[(pol, b)][mname]["ci95"][idx] - cur_map[(pol, b)][mname]["ci95"][idx])
                                max_diff = max(max_diff, cdiff)
        parity = {"checked": True, "ok": max_diff <= 1e-10, "max_diff": max_diff}
        if not parity["ok"]:
            raise ValueError(f"Mode 1 parity against Step 3C failed: max_diff={max_diff}")

    # Annotate curves & extract focal contrasts
    full_curve = curve_m1 + curve_m2
    by_key = {(r["domain"], r["normalization"], r["policy"], r["budget_packets"]): r for r in full_curve}
    for r in full_curve:
        ref_cov = by_key[(r["domain"], r["normalization"], "A4-cov", r["budget_packets"])]
        ref_floor = by_key[(r["domain"], r["normalization"], "A4-cov-ntc-floor", r["budget_packets"])]
        r["delta_risk_vs_A4_cov"] = round(r["risk"] - ref_cov["risk"], 8)
        r["delta_risk_vs_A4_cov_ntc_floor"] = round(r["risk"] - ref_floor["risk"], 8)

    contrast_rows = extract_focal_contrasts("disjoint_sliced", scored_m1) + extract_focal_contrasts("whole_transcriptome_joint", scored_m2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    curve_fields = [
        "domain", "normalization", "family", "policy", "budget_packets", "spent_packets",
        "A_retained", "A_ntc_retained", "A_blocks", "n_locked_tasks", "n_verified_tasks",
        "R_retained", "R_blocks", "defer_rate", "risk", "risk_ci_low", "risk_ci_high",
        "risk_plugin", "corrected_mse", "delta_risk_vs_A4_cov", "delta_risk_vs_A4_cov_ntc_floor",
    ]
    with (args.out_dir / "step10_phase1_budget_curve.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=curve_fields)
        w.writeheader()
        w.writerows(full_curve)

    contrast_fields = [
        "mode", "normalization", "score_name", "budget_packets", "contrast", "left", "right",
        "delta_risk", "ci95_low", "ci95_high", "win", "tie", "loss", "delta_corrected_mse",
    ]
    with (args.out_dir / "step10_phase1_contrasts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=contrast_fields)
        w.writeheader()
        w.writerows(contrast_rows)

    drift_fields = [
        "score_name", "internal_scale", "thinning_fraction", "median_base_umi", "median_thinned_umi",
        "module", "n_targets", "ntc_cells", "tau_SDI", "ntc_mean_shift", "contrast_signed_drift_mean",
        "contrast_abs_drift_mean", "signed_drift_over_tau", "abs_signed_drift_over_tau",
        "abs_drift_over_tau", "attenuation_slope", "zero_depth_dropped_cells",
    ]
    with (args.out_dir / "step10_low_depth_drift.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=drift_fields)
        w.writeheader()
        w.writerows(drift_rows)

    summary = {
        "protocol": lock["protocol"],
        "phase": "Step10_Phase1_10.1_to_10.3",
        "seed": lock["seed"],
        "parity_vs_step3c": parity,
        "disjoint_cell_ledger": ledger,
        "low_depth_drift": drift_rows,
        "focal_contrasts": contrast_rows,
        "verification": {
            "disjoint_sliced": {k: {"comparisons": v["comparisons"], "scored": v["scored"]} for k, v in scored_m1.items()},
            "whole_transcriptome_joint": {k: {"comparisons": v["comparisons"], "scored": v["scored"]} for k, v in scored_m2.items()},
        },
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }
    r3b.write_json(args.out_dir / "step10_phase1_results.json", summary)
    print(f"Step 10 Phase 1 finished in {summary['elapsed_seconds']:.2f}s | parity_ok={parity['ok']} max_diff={parity['max_diff']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5ad", required=True)
    p.add_argument("--lock", type=Path, default=Path(__file__).with_name("step3b_protocol_lock.json"))
    p.add_argument("--baseline-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("results_k562_step10_phase1_20261128"))
    run(p.parse_args())
