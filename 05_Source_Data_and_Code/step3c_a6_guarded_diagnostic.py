#!/usr/bin/env python3
"""Step 3C diagnostic: evaluate zero-tuned A6-guarded policies across B=0..32 on K562."""

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

import step3b_replogle_replay as r3b
import step4_cost_frontier as s4


ALL_POLICIES = (
    "A6",
    "A6-ntc-floor",
    "A6-eb",
    "A6-eb-floor",
    "A4-cov",
    "A4-diag",
    "Equal",
)


def init_eb_priors(modules, scale):
    """Fit module-level zero-centered empirical-Bayes prior variance strictly from I_pilot."""
    priors = []
    for m in modules:
        p_init, v_init = r3b.estimate(m["means"], m["counts"], m["cov"])
        v_eff = np.maximum(1e-12, v_init * (scale ** 2))
        var_obs = float(np.var(p_init, ddof=1)) if len(p_init) > 1 else float(np.mean(p_init ** 2))
        tau0_sq = max(1e-4, var_obs - float(np.mean(v_eff)))
        priors.append({"tau0_sq": tau0_sq, "var_obs": var_obs, "mean_v_eff": float(np.mean(v_eff))})
    return priors


def priority_guarded(module, counts, means, arm, packet, policy, scale, cfg, nodes, weights, prior=None):
    """Score candidate packet purchase with optional EB shrinkage and tie-breaker."""
    var = module["diag"] if policy == "A4-diag" else module["cov"]
    p, current = r3b.estimate(means, counts, var)
    new_count = counts.copy()
    new_count[arm] += packet
    _, future = r3b.estimate(means, new_count, var)
    a4_gain = float(np.sum(current - future))
    if policy in ("A4-cov", "A4-diag"):
        return (a4_gain, 0.0)

    if policy in ("A6-eb", "A6-eb-floor") and prior is not None:
        tau0_sq = prior["tau0_sq"]
        v_obs = np.maximum(1e-12, current * (scale ** 2))
        v_fut = np.maximum(1e-12, future * (scale ** 2))
        shrink = tau0_sq / (tau0_sq + v_obs)
        p_eff = shrink * p
        var_now = v_obs * shrink
        var_fut = (v_fut * tau0_sq) / (v_fut + tau0_sq)
        var_step = np.maximum(0.0, var_now - var_fut)
    else:
        p_eff = p
        var_now = np.maximum(1e-12, current * (scale ** 2))
        var_fut = np.maximum(1e-12, future * (scale ** 2))
        var_step = np.maximum(0.0, (current - future) * (scale ** 2))

    now = np.min(r3b.losses(r3b.positive_probability(p_eff, var_now, module["tau"]), cfg), axis=0)
    draws = p_eff[:, None] + np.sqrt(2.0 * var_step)[:, None] * nodes
    expected = (
        np.min(r3b.losses(r3b.positive_probability(draws, var_fut[:, None], module["tau"]), cfg), axis=0)
        @ weights
    )
    a6_gain = max(0.0, float(np.sum(now - expected)))
    return (a6_gain, a4_gain)


def replay_extended(screen, modules, policies, calibration, acq_scores, acq_rows, lock):
    """Replay all baseline and A6-guarded policies over identical Layer B streams."""
    cfg = lock["replay"]
    scale = calibration["scale"]
    packet = cfg["packet_cells"]
    nodes, weights = np.polynomial.hermite.hermgauss(cfg["quadrature_nodes"])
    weights /= np.sqrt(np.pi)
    priors = init_eb_priors(modules, scale) if modules else []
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
                if policy in ("A6-ntc-floor", "A6-eb-floor"):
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
                        key=lambda pair: priority_guarded(
                            modules[pair[0]], counts[pair[0]], means[pair[0]], pair[1], packet,
                            policy, scale, cfg, nodes, weights
                        )[0],
                    )
                else:
                    i, j = max(
                        active_candidates,
                        key=lambda pair: priority_guarded(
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


def build_plot(rows_curve, cost_rows, out_dir, lock):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "A6": "#007b76",
        "A6-ntc-floor": "#d95f02",
        "A6-eb": "#7570b3",
        "A6-eb-floor": "#e7298a",
        "A4-cov": "#245ca6",
        "A4-diag": "#b04a1e",
        "Equal": "#777777",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)

    # Panel a & b: Risk vs Budget for SDI & log1p_CPM
    for ax, norm, label in ((axes[0, 0], "SDI", "a  Primary SDI · Layer B Risk vs Budget"),
                            (axes[0, 1], "log1p_CPM", "b  log1p_CPM · Layer B Risk vs Budget")):
        for pol in ALL_POLICIES:
            pts = sorted((r for r in rows_curve if r["normalization"] == norm and r["policy"] == pol),
                         key=lambda r: r["budget_packets"])
            if not pts:
                continue
            ax.plot([r["budget_packets"] for r in pts], [r["risk"] for r in pts],
                    marker="o", lw=1.8 if pol.startswith("A6") or pol == "A4-cov" else 1.1,
                    ls="-" if pol != "Equal" else ":", color=colors[pol], label=pol)
        ax.set_title(label, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Acquisition budget (packets; 8 cells/packet)")
        ax.set_ylabel("Posterior decision risk")
        ax.grid(alpha=0.25)
    axes[0, 1].legend(fontsize=7.5, ncol=2, frameon=False)

    # Panel c: Cumulative NTC packets purchased on SDI Layer_B
    ax = axes[1, 0]
    for pol in ("A6", "A6-ntc-floor", "A6-eb", "A6-eb-floor", "A4-cov"):
        pts = sorted((r for r in rows_curve if r["normalization"] == "SDI" and r["policy"] == pol),
                     key=lambda r: r["budget_packets"])
        ax.plot([r["budget_packets"] for r in pts], [r["A_ntc_retained"] // 8 for r in pts],
                marker="s", lw=1.8, color=colors[pol], label=pol)
    ax.set_title("c  Cumulative NTC Packets Purchased (SDI)", loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel("Acquisition budget (packets)")
    ax.set_ylabel("NTC packets purchased")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, frameon=False)

    # Panel d: Cost frontier (Pooled Perturb-seq mid 2.5x, SDI)
    ax = axes[1, 1]
    for pol in ("A6", "A6-ntc-floor", "A6-eb", "A6-eb-floor", "A4-cov"):
        pts = sorted((r for r in cost_rows
                      if r["normalization"] == "SDI" and r["modality"] == "Pooled Perturb-seq"
                      and r["quote"] == "mid" and r["policy"] == pol),
                     key=lambda r: r["incremental_A_usd"])
        if pts:
            ax.plot([r["incremental_A_usd"] for r in pts], [r["risk"] for r in pts],
                    marker="o", lw=1.8, color=colors[pol], label=pol)
    ax.set_title("d  Pooled Perturb-seq Frontier (SDI · mid · 2.5×)", loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel("Incremental A cost (USD)")
    ax.set_ylabel("Posterior decision risk")
    ax.grid(alpha=0.25)

    fig.suptitle("Replogle K562 Step 3C Diagnostic: Guarded A6 vs Myopic A6 & A4-cov", fontsize=11.5)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"Figure_Step3C_A6_Guarded_Diagnostic.{ext}", dpi=200)
    plt.close(fig)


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

        scenarios, states, priors_map = {}, {}, {}
        for scale in r3b.SCALES:
            for family, (panels, labels, n_ntc) in families.items():
                key = f"{scale}/{family}"
                pilot_streams = b_pilot if family == "Layer_B" else dict.fromkeys(panels, a_pilot)
                modules, tasks, used, attrition = r3b.prepare_scenario(
                    screen, (scale, family, panels, labels, n_ntc), pilot_streams,
                    fit_scores, fit_diag, fit_rows, fit, fit_valid,
                    pilot_scores, pilot_rows, lock)
                if family in ("high_NTC", "NTC_vs_NTC"):
                    scarce = states[f"{scale}/directional_scarce_NTC"]
                    if not scarce and modules:
                        modules, tasks, used = [], [], np.empty(0, dtype=int)
                    for module in modules:
                        module["tau"] = scarce[0]["tau"]
                calibration = r3b.calibrate(modules, replay_cfg, family)
                scenarios[key] = {
                    "normalization": scale, "family": family, "tasks": tasks,
                    "calibration": calibration, "I_attrition": attrition,
                    "I_by_block": r3b.counts_by_block(screen, np.r_[fit_rows[fit_valid], used]),
                    "I_guide_targets": r3b.original_target_count(screen, np.r_[fit_rows[fit_valid], used]),
                }
                states[key] = modules

        max_cells = max(replay_cfg["budget_packets"]) * replay_cfg["packet_cells"]
        a_groups = screen.sample(split["A"], pool_targets,
                                 dict.fromkeys(pool_targets, max_cells * len(directional)), next(seeds), False)
        acquire_rows = r3b.joined_rows(a_groups)
        a_scores, a_valid = r3b.score_rows(screen, acquire_rows, programs, lock)
        a_groups = r3b.retained_groups(a_groups, acquire_rows, a_valid)
        b_acq = r3b.panel_streams(a_groups, directional, next(seeds))
        _ = r3b.panel_streams(a_groups, ["single"], next(seeds))["single"]

        layerb_scenarios = {}
        for scale in r3b.SCALES:
            key = f"{scale}/Layer_B"
            modules = states[key]
            for m in modules:
                assignment = b_acq[m["panel"]]
                m["streams"] = [assignment[arm] for arm in m["arms"]]
            snaps, priors = replay_extended(screen, modules, ALL_POLICIES, scenarios[key]["calibration"],
                                            a_scores[scale], acquire_rows, lock)
            scenarios[key]["snapshots"] = snaps
            layerb_scenarios[key] = scenarios[key]
            priors_map[key] = priors

        frozen_targets = sorted({target for sc in scenarios.values() for _, target in sc["tasks"]})
        if args.freeze_external:
            frozen = {
                "protocol": lock["protocol"],
                "seed": lock["seed"],
                "programs": programs,
                "targets": frozen_targets,
                "scenarios": layerb_scenarios,
            }
            with args.freeze_external.open("x", encoding="utf-8") as handle:
                json.dump(frozen, handle, indent=2, allow_nan=False)
                handle.write("\n")
            print("Frozen K562 I/A predictions and actions before reading either reference pool")
            return
        arms, retained, boot, _ = r3b.verify(screen, split["R"], programs, frozen_targets, lock, next(seeds))
        scored, curve = r3b.evaluate(screen, "primary", split["R"], layerb_scenarios, arms, retained, boot, lock)

    # Parity check against locked baseline if supplied
    parity = {"checked": False, "ok": None, "max_diff": None}
    if args.baseline_json and args.baseline_json.exists():
        base = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        max_diff = 0.0
        for scale in r3b.SCALES:
            key = f"{scale}/Layer_B"
            base_map = {(x["policy"], x["budget_packets"]): x["metrics"]
                        for x in base["verification"]["primary"]["scenarios"][key]["scored"]}
            cur_map = {(x["policy"], x["budget_packets"]): x["metrics"]
                       for x in scored[key]["scored"]}
            for k in ("A6", "A4-cov", "A4-diag", "Equal"):
                for b in replay_cfg["budget_packets"]:
                    for mname in ("risk", "corrected_mse"):
                        diff = abs(base_map[(k, b)][mname]["mean"] - cur_map[(k, b)][mname]["mean"])
                        max_diff = max(max_diff, diff)
        parity = {"checked": True, "ok": max_diff <= 1e-10, "max_diff": max_diff}
        if not parity["ok"]:
            raise ValueError(f"Baseline parity failed: max_diff={max_diff}")

    # Augment curve with delta_risk vs A4-cov and purchase breakdown
    by_norm_bud = {(r["normalization"], r["policy"], r["budget_packets"]): r for r in curve}
    snap_lookup = {
        (sc["normalization"], s["policy"], s["budget_packets"]): s
        for sc in layerb_scenarios.values() for s in sc["snapshots"]
    }
    purchase_breakdown = {}
    for r in curve:
        ref_cov = by_norm_bud[(r["normalization"], "A4-cov", r["budget_packets"])]
        r["delta_risk_vs_A4_cov"] = round(r["risk"] - ref_cov["risk"], 8)
        snap = snap_lookup[(r["normalization"], r["policy"], r["budget_packets"])]
        ntc_mod = dict(Counter(p["module"] for p in snap["purchases"] if p["arm"] == r3b.NTC))
        trt_mod = dict(Counter(p["module"] for p in snap["purchases"] if p["arm"] != r3b.NTC))
        purchase_breakdown[f"{r['normalization']}|{r['policy']}|B={r['budget_packets']}"] = {
            "ntc_packets": sum(ntc_mod.values()),
            "trt_packets": sum(trt_mod.values()),
            "ntc_by_mod": ntc_mod,
            "trt_by_mod": trt_mod,
        }

    # Cost pricing at default 2.5x yield across 3 modalities x 3 quotes
    cost_cfg = lock["cost"]
    mult = cost_cfg["default_yield_multiplier"]
    cost_rows = []
    for r in curve:
        key = f"{r['normalization']}/Layer_B"
        sc = layerb_scenarios[key]
        ver = scored[key]
        snap = snap_lookup[(r["normalization"], r["policy"], r["budget_packets"])]
        for label, modality in cost_cfg["modalities"].items():
            for q, quote in enumerate(cost_cfg["quotes"]):
                st_i = s4.stage_price(sc["I_by_block"], mult, q, modality, cost_cfg, "pilot", sc["I_guide_targets"] + 1)
                st_r = s4.stage_price(ver["R_by_block"], mult, q, modality, cost_cfg, "verification")
                st_a = s4.stage_price(snap["A_by_block"], mult, q, modality, cost_cfg, "acquisition")
                cost_rows.append({
                    "normalization": r["normalization"], "policy": r["policy"],
                    "budget_packets": r["budget_packets"], "risk": r["risk"],
                    "corrected_mse": r["corrected_mse"], "modality": label, "quote": quote,
                    "yield_multiplier": mult,
                    "fixed_overhead_usd": round(st_i["total_usd"] + st_r["total_usd"], 2),
                    "incremental_A_usd": st_a["total_usd"],
                    "total_usd": round(st_i["total_usd"] + st_r["total_usd"] + st_a["total_usd"], 2),
                })

    # Compute equal-risk savings vs A4-cov for each policy/modality/quote/normalization
    tol = lock["verification"]["tie_tolerance"]
    for norm in r3b.SCALES:
        for label in cost_cfg["modalities"]:
            for quote in cost_cfg["quotes"]:
                sub = [x for x in cost_rows if x["normalization"] == norm and x["modality"] == label and x["quote"] == quote]
                cov_pts = [x for x in sub if x["policy"] == "A4-cov"]
                for x in sub:
                    matches = [c for c in cov_pts if c["risk"] <= x["risk"] + tol]
                    if matches:
                        best = min(matches, key=lambda c: (c["incremental_A_usd"], c["budget_packets"]))
                        x["equal_risk_savings_vs_A4_cov_usd"] = round(best["incremental_A_usd"] - x["incremental_A_usd"], 2)
                        x["equal_risk_budget_vs_A4_cov"] = best["budget_packets"]
                    else:
                        x["equal_risk_savings_vs_A4_cov_usd"] = None
                        x["equal_risk_budget_vs_A4_cov"] = None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    curve_fields = [
        "domain", "normalization", "family", "policy", "budget_packets", "spent_packets",
        "A_retained", "A_ntc_retained", "A_blocks", "n_locked_tasks", "n_verified_tasks",
        "R_retained", "R_blocks", "defer_rate", "risk", "risk_ci_low", "risk_ci_high",
        "risk_plugin", "corrected_mse", "delta_risk_vs_A4_cov",
    ]
    with (args.out_dir / "step3c_budget_curve.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=curve_fields)
        w.writeheader()
        w.writerows(curve)

    cost_fields = [
        "normalization", "policy", "budget_packets", "risk", "corrected_mse", "modality",
        "quote", "yield_multiplier", "fixed_overhead_usd", "incremental_A_usd", "total_usd",
        "equal_risk_savings_vs_A4_cov_usd", "equal_risk_budget_vs_A4_cov",
    ]
    with (args.out_dir / "step3c_cost_frontier_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cost_fields)
        w.writeheader()
        w.writerows(cost_rows)

    build_plot(curve, cost_rows, args.out_dir, lock)
    out = {
        "protocol": lock["protocol"],
        "diagnostic": "Step3C_A6_guarded",
        "seed": lock["seed"],
        "parity": parity,
        "eb_priors_from_I_pilot": priors_map,
        "purchase_breakdown": purchase_breakdown,
        "verification": {k: {"comparisons": v["comparisons"], "scored": v["scored"]} for k, v in scored.items()},
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }
    r3b.write_json(args.out_dir / "step3c_a6_guarded_results.json", out)
    print(f"Step 3C finished in {out['elapsed_seconds']:.2f}s | parity_ok={parity['ok']} max_diff={parity['max_diff']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5ad", required=True)
    p.add_argument("--lock", type=Path, default=Path(__file__).with_name("step3b_protocol_lock.json"))
    p.add_argument("--baseline-json", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("results_k562_step3c_diagnostic_20261128"))
    p.add_argument("--freeze-external", type=Path, help="Write K562 I/A snapshots and stop before reference access")
    run(p.parse_args())
