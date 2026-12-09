#!/usr/bin/env python3
"""Stage 3 (G2 W2 Primary Replay + G3 W3 Confirmation + Symmetric Cross-Day 9-Well Reference).

Strictly follows PerturbDecide_C2_Validation_Protocol_V1.1.md (frozen G1 config & role manifests).
"""
import csv
import gzip
import hashlib
import json
import math
import os
import tarfile
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
import numpy as np

SCRATCH = Path(os.environ.get("PERTURBDECIDE_C2_INPUT", "drugseq_inputs"))
OUT_ROOT = Path(os.environ.get("PERTURBDECIDE_C2_RUN", "c2_drugseq_run"))
G0_DIR = OUT_ROOT / "g0"
G1_DIR = OUT_ROOT / "g1"
G2_DIR = OUT_ROOT / "g2"
G3_DIR = OUT_ROOT / "g3"
for d in (G2_DIR, G3_DIR):
    d.mkdir(parents=True, exist_ok=True)

TAR_PATH = SCRATCH / "GSE176150_RAW.tar"
MODULES = ["M1", "M2", "M3", "M4"]
BUDGETS = [0, 4, 8, 16, 32]
NONZERO_BUDGETS = [4, 8, 16, 32]
GH_X, GH_W = np.polynomial.hermite.hermgauss(16)
GH_Z = np.sqrt(2.0) * GH_X
GH_P = GH_W / np.sqrt(np.pi)


def ndtr(x):
    arr = np.asarray(x, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    if arr.ndim == 0:
        return 0.5 * (1.0 + math.erf(float(arr) * inv_s2))
    return np.fromiter((0.5 * (1.0 + math.erf(v * inv_s2)) for v in arr.ravel()), dtype=np.float64, count=arr.size).reshape(arr.shape)


def t_cdf_df2(x):
    """Exact CDF of Student-t with df=2: 0.5 + x / (2 * sqrt(2 + x^2))."""
    return 0.5 + x / (2.0 * math.sqrt(2.0 + x * x))


def outside_prob_norm(mean, var, tau):
    sd = math.sqrt(max(var, 1e-30))
    return float(ndtr((-tau - mean) / sd) + ndtr((mean - tau) / sd))


def outside_prob_t2(mean, var, tau):
    sd = math.sqrt(max(var, 1e-30))
    return float(t_cdf_df2((-tau - mean) / sd) + (1.0 - t_cdf_df2((tau - mean) / sd)))


def best_action(p_out, c_u=0.25):
    losses = (p_out, 1.0 - p_out, c_u)
    idx = int(np.argmin(losses))
    return ("within", "outside", "defer")[idx]


def action_loss(act, q_r, c_u=0.25):
    if act == "within":
        return q_r
    if act == "outside":
        return 1.0 - q_r
    return c_u


def a6_one_step_gain(mean, var_cur, var_drop, tau, c_u=0.25):
    if var_drop <= 0.0:
        return 0.0
    var_new = max(var_cur - var_drop, 1e-30)
    p_cur = outside_prob_norm(mean, var_cur, tau)
    cur_loss = min(p_cur, 1.0 - p_cur, c_u)
    mu_next = mean + math.sqrt(var_drop) * GH_Z
    sd_new = math.sqrt(var_new)
    p_next = ndtr((-tau - mu_next) / sd_new) + ndtr((mu_next - tau) / sd_new)
    exp_next = float(np.sum(GH_P * np.minimum(np.minimum(p_next, 1.0 - p_next), c_u)))
    return max(0.0, cur_loss - exp_next)


def read_tsv(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def extract_day_well_scores(day_plates, plate_to_member, target_gene_weights, well_tot_umi):
    """Extract 4-module log(1+CPM) scores for all wells on day_plates (64 frozen genes only)."""
    needed_genes = set(target_gene_weights.keys())
    scores = {}  # well_key -> np.array(4,)
    with tarfile.open(TAR_PATH, "r") as tf:
        for pbc in day_plates:
            ef = tf.extractfile(plate_to_member[pbc])
            with gzip.open(ef, "rt", encoding="utf-8") as gz:
                header = gz.readline().rstrip("\r\n").split("\t")
                ckeys = header[1:]
                ncols = len(ckeys)
                p_scores = np.zeros((4, ncols), dtype=np.float64)
                tot_arr = np.array([well_tot_umi[k] for k in ckeys], dtype=np.float64)
                found = 0
                for line in gz:
                    tab1 = line.find("\t")
                    gid = line[:tab1]
                    if gid in needed_genes:
                        m_idx, w = target_gene_weights[gid]
                        vals = np.fromiter((int(x) for x in line[tab1 + 1:].rstrip("\r\n").split("\t")), dtype=np.float64, count=ncols)
                        cpm = (vals / np.maximum(tot_arr, 1.0)) * 1e6
                        p_scores[m_idx] += w * np.log1p(cpm)
                        found += 1
                        if found == len(needed_genes):
                            break
                assert found == len(needed_genes), f"Plate {pbc}: found {found}/{len(needed_genes)} module genes"
                for idx, k in enumerate(ckeys):
                    scores[k] = p_scores[:, idx].copy()
    return scores


def select_pilot_scale(means_i, vars_i, taus, scale_grid, c_u=0.25):
    """Select s0 from scale_grid: defer in [0.20, 0.40], closest to 0.30, closest to 1 on log scale, then smaller."""
    n_tasks = len(means_i)
    best_key = None
    best_s = None
    best_counts = None
    for s in scale_grid:
        s2 = s * s
        counts = Counter()
        for j in range(n_tasks):
            m_idx = j % 4
            p = outside_prob_norm(means_i[j], s2 * vars_i[j], taus[m_idx])
            counts[best_action(p, c_u)] += 1
        dr = counts["defer"] / n_tasks
        in_band = 0 if (0.20 <= dr <= 0.40) else 1
        key = (in_band, abs(dr - 0.30), abs(math.log(s)), s)
        if best_key is None or key < best_key:
            best_key = key
            best_s = s
            best_counts = dict(counts)
    return best_s, best_counts


def run_policy_trajectory(
    policy_name,
    plates,
    conditions,
    init_scores,   # dict[(plate, Sample)] -> list of 4-vec (DMSO uses Sample='DMSO')
    a_queues,      # dict[(plate, Sample)] -> list of (well_key, 4-vec)
    var_trt,       # dict[(Sample, m_idx)] -> float
    var_dmso,      # np.array(4,)
    taus,          # np.array(4,)
    s_acq,
    floor_mode="mean",   # 'mean' or 'median'
    tie_mode="roster",   # 'roster' or 'variance_first'
    c_u=0.25,
    max_budget=32,
):
    """Run one policy from B=0..max_budget, returning state snapshots at BUDGETS and round ledger."""
    # Mutable arm counts & sums per (plate, Sample)
    n_arm = {}
    sum_arm = {}
    q_ptr = {}
    for pl in plates:
        for s in conditions + ["DMSO"]:
            vals = init_scores[(pl, s)]
            n_arm[(pl, s)] = len(vals)
            sum_arm[(pl, s)] = np.sum(vals, axis=0).astype(np.float64)
            q_ptr[(pl, s)] = 0

    # Fixed roster of candidate arms: (plate, 'DMSO') then (plate, condition) in stable order
    arm_roster = []
    for pl in plates:
        arm_roster.append((pl, "DMSO"))
    for s in conditions:
        for pl in plates:
            arm_roster.append((pl, s))

    bought_count = Counter()
    s2 = s_acq * s_acq
    use_floor = policy_name in ("A4-cov-floor", "A6-floor")
    is_a6 = policy_name in ("A6", "A6-floor")
    is_a4 = policy_name in ("A4-cov", "A4-cov-floor")
    is_equal = policy_name == "Equal"
    is_b0 = policy_name == "B0"

    def snapshot():
        """Return task-level (96,) unscaled means, unscaled vars, plus per-plate arm counts/means."""
        means = np.zeros(len(conditions) * 4, dtype=np.float64)
        uvars = np.zeros(len(conditions) * 4, dtype=np.float64)
        t_means = np.zeros(len(conditions) * 4, dtype=np.float64)
        c_means = np.zeros(len(conditions) * 4, dtype=np.float64)
        t_vars = np.zeros(len(conditions) * 4, dtype=np.float64)
        c_vars = np.zeros(len(conditions) * 4, dtype=np.float64)
        for ci, s in enumerate(conditions):
            tm = np.zeros(4)
            cm = np.zeros(4)
            tv = np.zeros(4)
            cv = np.zeros(4)
            for pl in plates:
                nt = n_arm[(pl, s)]
                nc = n_arm[(pl, "DMSO")]
                tm += (sum_arm[(pl, s)] / nt) / 3.0
                cm += (sum_arm[(pl, "DMSO")] / nc) / 3.0
                for mi in range(4):
                    tv[mi] += var_trt[(s, mi)] / (9.0 * nt)
                    cv[mi] += var_dmso[mi] / (9.0 * nc)
            for mi in range(4):
                idx = ci * 4 + mi
                t_means[idx] = tm[mi]
                c_means[idx] = cm[mi]
                t_vars[idx] = tv[mi]
                c_vars[idx] = cv[mi]
                means[idx] = tm[mi] - cm[mi]
                uvars[idx] = tv[mi] + cv[mi]
        dmso_counts = {pl: n_arm[(pl, "DMSO")] for pl in plates}
        return {
            "means": means, "uvars": uvars,
            "t_means": t_means, "c_means": c_means,
            "t_vars": t_vars, "c_vars": c_vars,
            "dmso_counts": dmso_counts,
        }

    snaps = {0: snapshot()}
    ledger = []
    if is_b0:
        for b in NONZERO_BUDGETS:
            snaps[b] = snaps[0]
        return snaps, ledger

    K_p = len(conditions)
    for rnd in range(1, max_budget + 1):
        legal = [arm for arm in arm_roster if q_ptr[arm] < len(a_queues[arm])]
        if not legal:
            break

        # Compute floor priority set
        floor_cands = []
        if use_floor:
            for pl in plates:
                if (pl, "DMSO") in legal:
                    nt_list = [n_arm[(pl, s)] for s in conditions]
                    agg_nt = float(np.mean(nt_list)) if floor_mode == "mean" else float(np.median(nt_list))
                    req_nc = int(math.ceil(math.sqrt(K_p) * agg_nt))
                    if n_arm[(pl, "DMSO")] < req_nc:
                        floor_cands.append((pl, "DMSO"))

        floor_triggered = len(floor_cands) > 0
        cand_pool = floor_cands if floor_triggered else legal

        # Score candidate arms
        cur_snap = snapshot()
        cur_means = cur_snap["means"]
        cur_uvars = cur_snap["uvars"]

        def score_arm(arm):
            pl, s = arm
            if is_equal:
                return (-bought_count[arm], 0.0)
            v_gain = 0.0
            a6_gain = 0.0
            if s == "DMSO":
                nc = n_arm[(pl, "DMSO")]
                drop_c = var_dmso / (9.0 * nc * (nc + 1.0))
                v_gain = float(K_p * np.sum(drop_c))
                if is_a6:
                    for ci in range(K_p):
                        for mi in range(4):
                            idx = ci * 4 + mi
                            a6_gain += a6_one_step_gain(cur_means[idx], s2 * cur_uvars[idx], s2 * drop_c[mi], taus[mi], c_u)
            else:
                ci = conditions.index(s)
                nt = n_arm[(pl, s)]
                for mi in range(4):
                    drop_t = var_trt[(s, mi)] / (9.0 * nt * (nt + 1.0))
                    v_gain += drop_t
                    if is_a6:
                        idx = ci * 4 + mi
                        a6_gain += a6_one_step_gain(cur_means[idx], s2 * cur_uvars[idx], s2 * drop_t, taus[mi], c_u)
            if is_a4:
                return (v_gain, v_gain)
            return (a6_gain, v_gain)

        scored = []
        for r_idx, arm in enumerate(cand_pool):
            p_sc, v_sc = score_arm(arm)
            scored.append((arm, p_sc, v_sc, arm_roster.index(arm)))

        # Exact tie breaking
        if tie_mode == "roster":
            scored.sort(key=lambda x: (-x[1], x[3]))
        else:
            scored.sort(key=lambda x: (-x[1], -x[2], x[3]))

        chosen_arm, chosen_sc, chosen_v, _ = scored[0]

        # Check if floor actually changed the action (only if floor_triggered)
        floor_changed = False
        if floor_triggered:
            all_scored = [(arm, *score_arm(arm), arm_roster.index(arm)) for arm in legal]
            if tie_mode == "roster":
                all_scored.sort(key=lambda x: (-x[1], x[3]))
            else:
                all_scored.sort(key=lambda x: (-x[1], -x[2], x[3]))
            floor_changed = (all_scored[0][0] != chosen_arm)

        # Reveal next physical well from chosen_arm queue
        wk, vec4 = a_queues[chosen_arm][q_ptr[chosen_arm]]
        q_ptr[chosen_arm] += 1
        n_arm[chosen_arm] += 1
        sum_arm[chosen_arm] += vec4
        bought_count[chosen_arm] += 1

        ledger.append({
            "round": rnd, "plate": chosen_arm[0], "arm": chosen_arm[1], "well_key": wk,
            "primary_score": chosen_sc, "var_gain": chosen_v,
            "floor_triggered": floor_triggered, "floor_changed": floor_changed,
        })
        if rnd in BUDGETS:
            snaps[rnd] = snapshot()

    # Fill any remaining budgets if queue exhausted early
    last_snap = snaps[max(snaps.keys())]
    for b in BUDGETS:
        if b not in snaps:
            snaps[b] = last_snap
    return snaps, ledger


def terminal_actions(snap, taus, s_term, c_u=0.25):
    s2 = s_term * s_term
    acts = []
    for idx in range(len(snap["means"])):
        mi = idx % 4
        p = outside_prob_norm(snap["means"][idx], s2 * snap["uvars"][idx], taus[mi])
        acts.append(best_action(p, c_u))
    return acts


def score_actions_on_ref(acts, q_r_vec, c_u=0.25):
    return float(np.mean([action_loss(a, q, c_u) for a, q in zip(acts, q_r_vec)]))


def build_reference_q(plates, conditions, ref_scores, var_trt, var_dmso, taus, prior_mult=4.0, mode="norm"):
    """Build reference outside probability vector q_R (96,) under specified prior/model."""
    q_r = np.zeros(len(conditions) * 4, dtype=np.float64)
    theta_r = np.zeros(len(conditions) * 4, dtype=np.float64)
    se_r = np.zeros(len(conditions) * 4, dtype=np.float64)
    n_p = len(plates)
    for ci, s in enumerate(conditions):
        p_diffs = []
        v_mod = np.zeros(4, dtype=np.float64)
        for pl in plates:
            t_arr = np.array(ref_scores[(pl, s)], dtype=np.float64)
            c_arr = np.array(ref_scores[(pl, "DMSO")], dtype=np.float64)
            p_diffs.append(t_arr.mean(axis=0) - c_arr.mean(axis=0))
            for mi in range(4):
                v_mod[mi] += (var_trt[(s, mi)] / len(t_arr) + var_dmso[mi] / len(c_arr)) / (n_p * n_p)
        p_diffs = np.array(p_diffs)  # (n_p, 4)
        mean_d = p_diffs.mean(axis=0)
        for mi in range(4):
            idx = ci * 4 + mi
            theta_r[idx] = mean_d[mi]
            tau = taus[mi]
            if mode == "hard":
                q_r[idx] = 1.0 if abs(mean_d[mi]) > tau else 0.0
                se_r[idx] = math.sqrt(v_mod[mi])
            elif mode == "t_df2":
                sv = float(np.var(p_diffs[:, mi], ddof=1) / n_p)
                sv = max(sv, 1e-12)
                se_r[idx] = math.sqrt(sv)
                q_r[idx] = outside_prob_t2(mean_d[mi], sv, tau)
            else:
                vr = v_mod[mi]
                se_r[idx] = math.sqrt(vr)
                if prior_mult is None:  # flat prior
                    post_m, post_v = mean_d[mi], vr
                else:
                    pvar = (prior_mult * tau) ** 2
                    lam = pvar / (pvar + vr)
                    post_m, post_v = lam * mean_d[mi], lam * vr
                q_r[idx] = outside_prob_norm(post_m, post_v, tau)
    return q_r, theta_r, se_r


def run_m1(day_label, plates, conditions, cond_to_comp, init_scores, a_queues, ref_within, ref_cross, var_trt, var_dmso, seed_base, audit=None):
    """M1: Physical-well shared error & estimands (200 5-condition panels)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed_base, 2 if day_label == "W2" else 3, 201]))
    # Generate 200 distinct 5-condition panels preferring distinct compounds
    panels = []
    seen = set()
    attempts = 0
    while len(panels) < 200 and attempts < 5000:
        attempts += 1
        perm = rng.permutation(len(conditions))
        picked = []
        used_c = set()
        for i in perm:
            c = cond_to_comp[conditions[i]]
            if c not in used_c:
                picked.append(conditions[i])
                used_c.add(c)
                if len(picked) == 5:
                    break
        key = tuple(sorted(picked))
        if len(picked) == 5 and key not in seen:
            seen.add(key)
            panels.append(list(key))

    # Precompute within-day and cross-day reference contrasts per (plate_avg, condition)
    def day_ref_means(r_dict, r_plates):
        out = {}
        for s in conditions:
            diffs = [np.mean(r_dict[(pl, s)], axis=0) - np.mean(r_dict[(pl, "DMSO")], axis=0) for pl in r_plates]
            out[s] = np.mean(diffs, axis=0)
        return out

    rm_within = day_ref_means(ref_within, plates)
    rm_cross = day_ref_means(ref_cross, sorted({pl for (pl, _) in ref_cross.keys()}))

    # Single-target vs 5-target mean vs zero-sum contrast on each plate & module
    # Compare adding 1 DMSO well on plate p vs adding 1 treatment well on plate p (averaged across the 5 arms)
    single_pred_diff = []
    mean5_pred_diff = []
    zero_pred_diff = []
    single_err_within_diff = []
    mean5_err_within_diff = []
    single_err_cross_diff = []
    mean5_err_cross_diff = []
    m_star_vals = []

    for mi in range(4):
        for pl in plates:
            nc = len(init_scores[(pl, "DMSO")])
            vc_init = var_dmso[mi] / (9.0 * nc)
            d_vc = var_dmso[mi] / (9.0 * nc * (nc + 1.0))
            # First available DMSO well in A on plate pl
            control_well, dmso_new = a_queues[(pl, "DMSO")][0]
            c_init_mean = np.mean(init_scores[(pl, "DMSO")], axis=0)[mi]
            c_aug_mean = (np.sum(init_scores[(pl, "DMSO")], axis=0)[mi] + dmso_new[mi]) / (nc + 1.0)

            for panel_id, panel in enumerate(panels, start=1):
                # Per-arm initial variance and drops on plate pl (other 2 plates fixed)
                v_t_full = []
                d_vt_list = []
                est_init = []
                est_aug_t = []
                est_aug_c = []
                r_w = []
                r_x = []
                treatment_wells = []
                for s in panel:
                    nt_pl = len(init_scores[(pl, s)])
                    # Total variance across all 3 plates for single target
                    v_all_t = sum(var_trt[(s, mi)] / (9.0 * len(init_scores[(p2, s)])) for p2 in plates)
                    v_all_c = sum(var_dmso[mi] / (9.0 * len(init_scores[(p2, "DMSO")])) for p2 in plates)
                    v_t_full.append(v_all_t)
                    d_vt_list.append(var_trt[(s, mi)] / (9.0 * nt_pl * (nt_pl + 1.0)))

                    # Day-level initial estimate
                    e0 = np.mean([np.mean(init_scores[(p2, s)], axis=0)[mi] - np.mean(init_scores[(p2, "DMSO")], axis=0)[mi] for p2 in plates])
                    treatment_well, t_new = a_queues[(pl, s)][0]
                    treatment_wells.append(treatment_well)
                    t_init_pl = np.mean(init_scores[(pl, s)], axis=0)[mi]
                    t_aug_pl = (np.sum(init_scores[(pl, s)], axis=0)[mi] + t_new[mi]) / (nt_pl + 1.0)
                    e_t = e0 + (t_aug_pl - t_init_pl) / 3.0
                    e_c = e0 - (c_aug_mean - c_init_mean) / 3.0
                    est_init.append(e0)
                    est_aug_t.append(e_t)
                    est_aug_c.append(e_c)
                    r_w.append(rm_within[s][mi])
                    r_x.append(rm_cross[s][mi])

                v_all_c = sum(var_dmso[mi] / (9.0 * len(init_scores[(p2, "DMSO")])) for p2 in plates)
                # 1. Single-target relative variance drop (NTC minus Trt, in pp), averaged over 5 targets
                rel_s_c = np.mean([d_vc / (vt + v_all_c) for vt in v_t_full]) * 100.0
                rel_s_t = np.mean([dvt / (vt + v_all_c) for vt, dvt in zip(v_t_full, d_vt_list)]) * 100.0
                single_pred_diff.append(rel_s_c - rel_s_t)

                # 2. 5-target equal-weight mean relative variance drop
                v_m5_init = np.sum(v_t_full) / 25.0 + v_all_c
                rel_m5_c = (d_vc / v_m5_init) * 100.0
                rel_m5_t = (np.mean(d_vt_list) / 25.0 / v_m5_init) * 100.0
                mean5_pred_diff.append(rel_m5_c - rel_m5_t)

                # 3. Zero-sum contrast [0.5, 0.5, -0.5, -0.5, 0]: shared control cancels exactly (d_vc_zero = 0)
                v_z_init = 0.25 * sum(v_t_full[:4])
                rel_z_t = (0.25 * np.mean(d_vt_list[:4]) / v_z_init) * 100.0
                zero_pred_diff.append(0.0 - rel_z_t)

                m_star = int(math.floor(math.sqrt(np.mean(d_vt_list) / d_vc))) + 1
                m_star_vals.append(m_star)

                # Held-out squared-error reduction (positive = NTC reduces error more than Trt)
                for ref_name, ref_v, s_out, m5_out in [
                    ("within", r_w, single_err_within_diff, mean5_err_within_diff),
                    ("cross", r_x, single_err_cross_diff, mean5_err_cross_diff),
                ]:
                    se_s_c = np.mean([(e0 - rv) ** 2 - (ec - rv) ** 2 for e0, ec, rv in zip(est_init, est_aug_c, ref_v)])
                    se_s_t = np.mean([(e0 - rv) ** 2 - (et - rv) ** 2 for e0, et, rv in zip(est_init, est_aug_t, ref_v)])
                    s_out.append(se_s_c - se_s_t)

                    m0, mc, mr = float(np.mean(est_init)), float(np.mean(est_aug_c)), float(np.mean(ref_v))
                    se_m5_c = (m0 - mr) ** 2 - (mc - mr) ** 2
                    # Adding 1 treatment well to arm k changes 5-target mean by (et_k - e0_k)/5
                    se_m5_t = float(np.mean([(m0 - mr) ** 2 - (m0 + (et - e0) / 5.0 - mr) ** 2 for e0, et in zip(est_init, est_aug_t)]))
                    m5_out.append(se_m5_c - se_m5_t)
                    if audit is not None:
                        pilot_error = (m0 - mr) ** 2
                        audit.append({
                            "day": day_label, "reference": ref_name, "plate": pl, "module": MODULES[mi],
                            "panel_id": panel_id, "conditions": "|".join(panel),
                            "control_well": control_well, "alternative_treatment_wells": "|".join(treatment_wells),
                            "pilot_panel_mean": m0, "control_updated_panel_mean": mc, "reference_panel_mean": mr,
                            "pilot_squared_error": pilot_error,
                            "control_squared_error": (mc - mr) ** 2,
                            "treatment_squared_error_mean": float(np.mean([(m0 + (et - e0) / 5.0 - mr) ** 2 for e0, et in zip(est_init, est_aug_t)])),
                            "treatment_minus_control_squared_error": se_m5_c - se_m5_t,
                            "single_treatment_minus_control_squared_error": se_s_c - se_s_t,
                            "single_predicted_control_minus_treatment_pp": rel_s_c - rel_s_t,
                            "mean5_predicted_control_minus_treatment_pp": rel_m5_c - rel_m5_t,
                            "zero_sum_predicted_control_minus_treatment_pp": -rel_z_t,
                            "model_crossover_size": m_star,
                        })

    return {
        "n_panels": len(panels),
        "n_panel_plate_module_evals": len(mean5_pred_diff),
        "single_target_pred_ntc_minus_trt_pp_median": float(np.median(single_pred_diff)),
        "single_target_pred_pct_favor_trt": float(np.mean(np.array(single_pred_diff) < 0) * 100.0),
        "mean5_pred_ntc_minus_trt_pp_median": float(np.median(mean5_pred_diff)),
        "mean5_pred_pct_favor_ntc": float(np.mean(np.array(mean5_pred_diff) > 0) * 100.0),
        "zerosum_pred_ntc_minus_trt_pp_median": float(np.median(zero_pred_diff)),
        "zerosum_pred_pct_favor_trt": float(np.mean(np.array(zero_pred_diff) < 0) * 100.0),
        "m_star_median": float(np.median(m_star_vals)),
        "m_star_min_max": [int(min(m_star_vals)), int(max(m_star_vals))],
        "within_day_R_single_pct_favor_trt": float(np.mean(np.array(single_err_within_diff) < 0) * 100.0),
        "within_day_R_mean5_pct_favor_ntc": float(np.mean(np.array(mean5_err_within_diff) > 0) * 100.0),
        "within_day_R_mean5_se_reduction_ntc_minus_trt_mean": float(np.mean(mean5_err_within_diff)),
        "cross_day_9well_R_single_pct_favor_trt": float(np.mean(np.array(single_err_cross_diff) < 0) * 100.0),
        "cross_day_9well_R_mean5_pct_favor_ntc": float(np.mean(np.array(mean5_err_cross_diff) > 0) * 100.0),
        "cross_day_9well_R_mean5_se_reduction_ntc_minus_trt_mean": float(np.mean(mean5_err_cross_diff)),
    }


def compute_m3_transitions_and_shapley(snap_off, snap_on, taus, s_term, q_r, c_u=0.25):
    """3x3 action transition matrix + exact 4-component Shapley decomposition (floor-on minus floor-off)."""
    acts_off = terminal_actions(snap_off, taus, s_term, c_u)
    acts_on = terminal_actions(snap_on, taus, s_term, c_u)
    n_tasks = len(acts_off)
    s2 = s_term * s_term

    trans_counts = Counter()
    trans_risk = defaultdict(float)
    for i in range(n_tasks):
        key = f"{acts_off[i]}->{acts_on[i]}"
        trans_counts[key] += 1
        trans_risk[key] += (action_loss(acts_on[i], q_r[i], c_u) - action_loss(acts_off[i], q_r[i], c_u)) / n_tasks

    st_off = (snap_off["t_means"], snap_off["c_means"], s2 * snap_off["t_vars"], s2 * snap_off["c_vars"])
    st_on = (snap_on["t_means"], snap_on["c_means"], s2 * snap_on["t_vars"], s2 * snap_on["c_vars"])

    def r_state(st):
        tm, cm, tv, cv = st
        tot = 0.0
        for i in range(n_tasks):
            act = best_action(outside_prob_norm(tm[i] - cm[i], tv[i] + cv[i], taus[i % 4]), c_u)
            tot += action_loss(act, q_r[i], c_u)
        return tot / n_tasks

    phi = np.zeros(4, dtype=np.float64)
    perms = list(permutations(range(4)))
    for perm in perms:
        cur = list(st_off)
        rp = r_state(cur)
        for ci in perm:
            cur[ci] = st_on[ci]
            rn = r_state(cur)
            phi[ci] += (rn - rp) / len(perms)
            rp = rn
    net = r_state(st_on) - r_state(st_off)
    assert abs(float(phi.sum()) - net) <= 1e-10
    return {
        "net_diff": float(net),
        "shapley": {
            "trt_mean": float(phi[0]),
            "dmso_mean": float(phi[1]),
            "trt_var": float(phi[2]),
            "dmso_var": float(phi[3]),
        },
        "transitions": {k: {"count": trans_counts[k], "risk_contrib": float(trans_risk[k])} for k in sorted(trans_counts)},
    }


def evaluate_day(day, plates, conditions, cond_to_comp, all_scores, role_rows, queue_rows, var_trt, var_dmso, cfg, other_day_plates, other_day_full_ref, out_dir, audit=None):
    """Run acquisition from I/A and score fixed actions against the defined references."""
    day_roles = [r for r in role_rows if r["day"] == day]
    init_scores = defaultdict(list)
    ref_within_scores = defaultdict(list)
    for r in day_roles:
        arm_key = (r["plate_barcode"], r["Sample"])
        vec = all_scores[r["well_key"]]
        if r["role"] == "I":
            init_scores[arm_key].append(vec)
        elif r["role"] == "R":
            ref_within_scores[arm_key].append(vec)

    # Build queues q=0..8
    queues_by_id = defaultdict(lambda: defaultdict(list))
    for qr in sorted([r for r in queue_rows if r["day"] == day], key=lambda x: (int(x["queue_id"]), int(x["order_in_arm"]))):
        qid = int(qr["queue_id"])
        arm_key = (qr["plate_barcode"], qr["Sample"])
        queues_by_id[qid][arm_key].append((qr["well_key"], all_scores[qr["well_key"]]))

    # Pilot operating point from I ONLY
    b0_snaps, _ = run_policy_trajectory("B0", plates, conditions, init_scores, queues_by_id[0], var_trt, var_dmso, np.ones(4), 1.0)
    pilot_snap = b0_snaps[0]
    taus = np.zeros(4, dtype=np.float64)
    for mi in range(4):
        abs_m = np.abs(pilot_snap["means"][mi::4])
        taus[mi] = max(float(np.percentile(abs_m, 65)), 1e-6)
    s0, init_counts_s0 = select_pilot_scale(pilot_snap["means"], pilot_snap["uvars"], taus, cfg["scale_grid"], cfg["defer_cost"])
    _, init_counts_s1 = select_pilot_scale(pilot_snap["means"], pilot_snap["uvars"], taus, [1.0], cfg["defer_cost"])

    # Acquisition receives only the I scores and ordered A inputs.
    policies = ["B0", "Equal", "A4-cov", "A4-cov-floor", "A6", "A6-floor"]
    primary_snaps = {}
    primary_ledgers = {}
    for pol in policies:
        sn, lg = run_policy_trajectory(pol, plates, conditions, init_scores, queues_by_id[0], var_trt, var_dmso, taus, s0, floor_mode="mean", tie_mode="roster")
        primary_snaps[pol] = sn
        primary_ledgers[pol] = lg

    # Sensitivity: variance_first tie & median floor on q=0
    sens_snaps = {}
    for label, fm, tm in [("median_floor", "median", "roster"), ("var_tie", "mean", "variance_first")]:
        sens_snaps[label] = {}
        for pol in ["A6", "A6-floor", "A4-cov-floor"]:
            sn, _ = run_policy_trajectory(pol, plates, conditions, init_scores, queues_by_id[0], var_trt, var_dmso, taus, s0, floor_mode=fm, tie_mode=tm)
            sens_snaps[label][pol] = sn

    # 2x2 scale factorial across q=0..8 (floor-off A6 and floor-on A6-floor at s_acq in {s0, 1.0})
    fact_snaps = {}  # (qid, pol, s_acq_idx) -> snaps
    for qid in range(0, 9):
        for s_idx, s_val in [(0, s0), (1, 1.0)]:
            for pol in ["A6", "A6-floor"]:
                sn, _ = run_policy_trajectory(pol, plates, conditions, init_scores, queues_by_id[qid], var_trt, var_dmso, taus, s_val, floor_mode="mean", tie_mode="roster")
                fact_snaps[(qid, pol, s_idx)] = sn

    # Hash primary action vectors before reference probabilities are computed.
    primary_actions = {
        pol: {str(b): terminal_actions(primary_snaps[pol][b], taus, s0) for b in BUDGETS}
        for pol in policies
    }
    locked_actions_digest = hashlib.sha256(
        json.dumps(primary_actions, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if audit is not None:
        audit["paths_and_actions"] = {"paths": primary_ledgers, "actions": primary_actions}
        audit["all_policy_reference_risks"] = []
        audit["fixed_path_cells"] = []
        audit["paired_precision"] = []
        audit["reference_tasks"] = []
        audit["primary_task_losses"] = []
        audit["alternative_queue_risks"] = []

    # Build reference probabilities and score the fixed actions.
    refs = {}
    refs["within_primary_4tau"], theta_r_w, se_r_w = build_reference_q(plates, conditions, ref_within_scores, var_trt, var_dmso, taus, prior_mult=4.0, mode="norm")
    refs["within_narrow_2tau"], _, _ = build_reference_q(plates, conditions, ref_within_scores, var_trt, var_dmso, taus, prior_mult=2.0, mode="norm")
    refs["within_flat"], _, _ = build_reference_q(plates, conditions, ref_within_scores, var_trt, var_dmso, taus, prior_mult=None, mode="norm")
    refs["within_hard"], _, _ = build_reference_q(plates, conditions, ref_within_scores, var_trt, var_dmso, taus, prior_mult=None, mode="hard")
    refs["within_t_df2"], _, _ = build_reference_q(plates, conditions, ref_within_scores, var_trt, var_dmso, taus, prior_mult=None, mode="t_df2")
    refs["cross_day_9well_4tau"], theta_r_x, se_r_x = build_reference_q(other_day_plates, conditions, other_day_full_ref, var_trt, var_dmso, taus, prior_mult=4.0, mode="norm")
    refs["cross_day_9well_hard"], _, _ = build_reference_q(other_day_plates, conditions, other_day_full_ref, var_trt, var_dmso, taus, prior_mult=None, mode="hard")
    # Leave-one-plate-out within-day R
    for drop_i, drop_pl in enumerate(plates):
        sub_pl = [p for p in plates if p != drop_pl]
        refs[f"within_lopo_drop_{drop_pl}"], _, _ = build_reference_q(sub_pl, conditions, ref_within_scores, var_trt, var_dmso, taus, prior_mult=4.0, mode="norm")

    def eval_risks(q_r_vec, s_term_val):
        out = {}
        for pol in policies:
            by_b = {b: score_actions_on_ref(terminal_actions(primary_snaps[pol][b], taus, s_term_val), q_r_vec) for b in BUDGETS}
            by_b["mean_B4_32"] = float(np.mean([by_b[b] for b in NONZERO_BUDGETS]))
            out[pol] = by_b
        return out

    risk_by_ref = {rname: eval_risks(qvec, s0) for rname, qvec in refs.items()}
    if audit is not None:
        for rname, table in risk_by_ref.items():
            for pol in policies:
                for b, value in table[pol].items():
                    audit["all_policy_reference_risks"].append({
                        "day": day, "reference": rname, "policy": pol, "budget": b, "risk": value,
                    })
        for rname, means, ses in (
            ("within_primary_4tau", theta_r_w, se_r_w),
            ("cross_day_9well_4tau", theta_r_x, se_r_x),
        ):
            for task, (theta, se, q) in enumerate(zip(means, ses, refs[rname])):
                mi = task % 4
                task_key = {"day": day, "reference": rname, "condition": conditions[task // 4], "module": MODULES[mi]}
                audit["reference_tasks"].append({**task_key, "contrast": theta, "se": se, "threshold": taus[mi], "q": q})
                for pol in policies:
                    for b in BUDGETS:
                        action = primary_actions[pol][str(b)][task]
                        audit["primary_task_losses"].append({
                            **task_key, "policy": pol, "budget": b, "action": action, "loss": action_loss(action, q),
                        })
        for qid, queues in sorted(queues_by_id.items()):
            for pol in policies:
                if pol in ("A6", "A6-floor"):
                    sn = fact_snaps[(qid, pol, 0)]
                elif qid == 0 or pol == "B0":
                    sn = primary_snaps[pol]
                else:
                    sn, _ = run_policy_trajectory(pol, plates, conditions, init_scores, queues, var_trt, var_dmso, taus, s0)
                for rname in ("within_primary_4tau", "cross_day_9well_4tau"):
                    qvec = refs[rname]
                    risks = {b: score_actions_on_ref(terminal_actions(sn[b], taus, s0), qvec) for b in NONZERO_BUDGETS}
                    for b, risk in (*risks.items(), ("mean_B4_32", float(np.mean(list(risks.values()))))):
                        audit["alternative_queue_risks"].append({
                            "day": day, "queue_id": qid, "reference": rname, "policy": pol, "budget": b, "risk": risk,
                        })

    # Primary paired contrasts across all references
    contrasts_by_ref = {}
    for rname, rtbl in risk_by_ref.items():
        contrasts_by_ref[rname] = {
            "A6floor_minus_B0": rtbl["A6-floor"]["mean_B4_32"] - rtbl["B0"]["mean_B4_32"],
            "A6floor_minus_Equal": rtbl["A6-floor"]["mean_B4_32"] - rtbl["Equal"]["mean_B4_32"],
            "A6floor_minus_A4floor": rtbl["A6-floor"]["mean_B4_32"] - rtbl["A4-cov-floor"]["mean_B4_32"],
            "A6floor_minus_A6": rtbl["A6-floor"]["mean_B4_32"] - rtbl["A6"]["mean_B4_32"],
            "A4floor_minus_A4": rtbl["A4-cov-floor"]["mean_B4_32"] - rtbl["A4-cov"]["mean_B4_32"],
            "A6_minus_B0": rtbl["A6"]["mean_B4_32"] - rtbl["B0"]["mean_B4_32"],
            "A6_minus_A4": rtbl["A6"]["mean_B4_32"] - rtbl["A4-cov"]["mean_B4_32"],
        }

    # Sensitivity: median floor & variance-first tie on within_primary_4tau and cross_day_9well_4tau
    sens_contrasts = {}
    for slabel, sdict in sens_snaps.items():
        sens_contrasts[slabel] = {}
        for rname in ["within_primary_4tau", "cross_day_9well_4tau"]:
            qv = refs[rname]
            r_a6f = float(np.mean([score_actions_on_ref(terminal_actions(sdict["A6-floor"][b], taus, s0), qv) for b in NONZERO_BUDGETS]))
            r_a6 = float(np.mean([score_actions_on_ref(terminal_actions(sdict["A6"][b], taus, s0), qv) for b in NONZERO_BUDGETS]))
            r_a4f = float(np.mean([score_actions_on_ref(terminal_actions(sdict["A4-cov-floor"][b], taus, s0), qv) for b in NONZERO_BUDGETS]))
            sens_contrasts[slabel][rname] = {
                "A6floor_minus_A6": r_a6f - r_a6,
                "A6floor_minus_A4floor": r_a6f - r_a4f,
            }

    # 2x2 Scale Factorial (q=0 + 8 queues) on both primary within-day R and cross-day 9-well R
    factorial_summary = {}
    for rname in ["within_primary_4tau", "cross_day_9well_4tau"]:
        qv = refs[rname]
        q_rows = []
        for qid in range(0, 9):
            D = {}
            for a_idx in (0, 1):
                for b_idx, s_t in [(0, s0), (1, 1.0)]:
                    r_on = float(np.mean([score_actions_on_ref(terminal_actions(fact_snaps[(qid, "A6-floor", a_idx)][b], taus, s_t), qv) for b in NONZERO_BUDGETS]))
                    r_off = float(np.mean([score_actions_on_ref(terminal_actions(fact_snaps[(qid, "A6", a_idx)][b], taus, s_t), qv) for b in NONZERO_BUDGETS]))
                    D[(a_idx, b_idx)] = r_on - r_off
            path_c = 0.5 * ((D[(1, 0)] - D[(0, 0)]) + (D[(1, 1)] - D[(0, 1)]))
            term_c = 0.5 * ((D[(0, 1)] - D[(0, 0)]) + (D[(1, 1)] - D[(1, 0)]))
            inter = D[(1, 1)] - D[(1, 0)] - D[(0, 1)] + D[(0, 0)]
            assert abs((path_c + term_c) - (D[(1, 1)] - D[(0, 0)])) <= 1e-12
            q_rows.append({
                "queue_id": qid,
                "D00": D[(0, 0)], "D01": D[(0, 1)], "D10": D[(1, 0)], "D11": D[(1, 1)],
                "path_comp": path_c, "term_comp": term_c, "interaction": inter,
                "fixed_path_term_change": D[(0, 1)] - D[(0, 0)],
            })
        if audit is not None:
            audit["fixed_path_cells"].extend({"day": day, "reference": rname, **row} for row in q_rows)
        alt = [r for r in q_rows if r["queue_id"] > 0]
        factorial_summary[rname] = {
            "primary_q0": q_rows[0],
            "alt8_D00_median_minmax": [float(np.median([r["D00"] for r in alt])), float(min(r["D00"] for r in alt)), float(max(r["D00"] for r in alt))],
            "alt8_D01_median_minmax": [float(np.median([r["D01"] for r in alt])), float(min(r["D01"] for r in alt)), float(max(r["D01"] for r in alt))],
            "alt8_D11_median_minmax": [float(np.median([r["D11"] for r in alt])), float(min(r["D11"] for r in alt)), float(max(r["D11"] for r in alt))],
            "alt8_fixed_path_term_change_median_minmax": [float(np.median([r["fixed_path_term_change"] for r in alt])), float(min(r["fixed_path_term_change"] for r in alt)), float(max(r["fixed_path_term_change"] for r in alt))],
        }

    # M3 Transitions & Shapley at B=8 and B=16 (on within_primary_4tau and cross_day_9well_4tau)
    m3_out = {}
    for rname in ["within_primary_4tau", "cross_day_9well_4tau"]:
        m3_out[rname] = {}
        for b in [8, 16]:
            m3_out[rname][f"B{b}"] = compute_m3_transitions_and_shapley(primary_snaps["A6"][b], primary_snaps["A6-floor"][b], taus, s0, refs[rname])

    # M1 Physical-well estimands
    m1_res = run_m1(day, plates, conditions, cond_to_comp, init_scores, queues_by_id[0], ref_within_scores,
                    other_day_full_ref, var_trt, var_dmso, cfg["base_seed"],
                    audit=None if audit is None else audit["paired_precision"])

    # Floor binding stats on q=0
    floor_stats = {}
    for pol in ["A6-floor", "A4-cov-floor"]:
        lg = primary_ledgers[pol]
        floor_stats[pol] = {
            "n_rounds": len(lg),
            "n_dmso_bought": sum(1 for x in lg if x["arm"] == "DMSO"),
            "n_floor_triggered": sum(1 for x in lg if x["floor_triggered"]),
            "n_floor_changed": sum(1 for x in lg if x["floor_changed"]),
            "dmso_counts_B32": primary_snaps[pol][32]["dmso_counts"],
        }

    # Reference diagnostics
    ref_diag = {
        "within_R_mean_SE": float(np.mean(se_r_w)),
        "cross_9well_R_mean_SE": float(np.mean(se_r_x)),
        "within_vs_cross_theta_corr": float(np.corrcoef(theta_r_w, theta_r_x)[0, 1]),
        "within_R_near_tau_frac": float(np.mean([abs(abs(t) - taus[i % 4]) <= se for i, (t, se) in enumerate(zip(theta_r_w, se_r_w))])),
    }

    summary = {
        "day": day,
        "plates": plates,
        "taus": [float(x) for x in taus],
        "s0": s0,
        "init_actions_s0": init_counts_s0,
        "init_actions_s1": init_counts_s1,
        "locked_actions_sha256": locked_actions_digest,
        "floor_stats_q0": floor_stats,
        "ref_diagnostics": ref_diag,
        "m1_estimands": m1_res,
        "m2_primary_risks_within": risk_by_ref["within_primary_4tau"],
        "m2_primary_risks_cross9well": risk_by_ref["cross_day_9well_4tau"],
        "m2_contrasts_by_ref": contrasts_by_ref,
        "m2_sens_tie_and_median_floor": sens_contrasts,
        "m2_factorial_summary": factorial_summary,
        "m3_transitions_and_shapley": m3_out,
    }
    if out_dir is not None:
        (out_dir / f"{day.lower()}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    cfg = json.loads((G1_DIR / "config_frozen.json").read_text(encoding="utf-8"))
    mod_rows = read_tsv(G1_DIR / "fit_module_weights.tsv")
    var_rows = read_tsv(G1_DIR / "fit_variance.tsv")
    panel_rows = read_tsv(G1_DIR / "panel_manifest.tsv")
    role_rows = read_tsv(G1_DIR / "role_manifest.tsv")
    queue_rows = read_tsv(G1_DIR / "role_queue_manifest.tsv")
    well_rows = read_tsv(G0_DIR / "well_manifest.tsv")
    input_rows = read_tsv(G0_DIR / "input_manifest.tsv")

    plate_to_member = {r["plate_barcode"]: r["tar_member"] for r in input_rows}
    well_tot_umi = {r["well_key"]: float(r["total_umi_no_ercc"]) for r in well_rows}
    mod_idx_map = {m: i for i, m in enumerate(MODULES)}
    target_gene_weights = {r["gene"]: (mod_idx_map[r["module"]], float(r["weight"])) for r in mod_rows}

    conditions = [r["Sample"] for r in panel_rows]
    cond_to_comp = {r["Sample"]: r["compound"] for r in panel_rows}
    var_trt = {(r["Sample"], mod_idx_map[r["module"]]): float(r["v_hat"]) for r in var_rows if r["arm_type"] == "treatment"}
    var_dmso = np.zeros(4, dtype=np.float64)
    for r in var_rows:
        if r["arm_type"] == "DMSO":
            var_dmso[mod_idx_map[r["module"]]] = float(r["v_hat"])

    w2_plates = cfg["plates_by_day"]["W2"]
    w3_plates = cfg["plates_by_day"]["W3"]

    print("Extracting 64-gene log(1+CPM) module scores for W2 and W3...")
    w2_scores = extract_day_well_scores(w2_plates, plate_to_member, target_gene_weights, well_tot_umi)
    w3_scores = extract_day_well_scores(w3_plates, plate_to_member, target_gene_weights, well_tot_umi)

    # Full-plate cross-day reference pools (all QC-passing wells on W2 and W3)
    def build_full_day_ref(day_label, scores_map):
        out = defaultdict(list)
        for r in well_rows:
            if r["batch_label"] == day_label and r["qc_pass"] == "True":
                samp = "DMSO" if r["is_dmso"] == "True" else r["Sample"]
                if samp == "DMSO" or samp in cond_to_comp:
                    out[(r["plate_barcode"], samp)].append(scores_map[r["well_key"]])
        return out

    w2_full_ref = build_full_day_ref("W2", w2_scores)
    w3_full_ref = build_full_day_ref("W3", w3_scores)

    audit_path = os.environ.get("PERTURBDECIDE_C2_AUDIT")
    summaries = []
    for day, plates, scores, other_plates, other_ref, out_dir in (
        ("W2", w2_plates, w2_scores, w3_plates, w3_full_ref, G2_DIR),
        ("W3", w3_plates, w3_scores, w2_plates, w2_full_ref, G3_DIR),
    ):
        print(f"=== {day} WHOLE-WELL REPLAY ===", flush=True)
        audit = {} if audit_path else None
        args = (day, plates, conditions, cond_to_comp)
        common = (role_rows, queue_rows, var_trt, var_dmso, cfg, other_plates)
        summary = evaluate_day(*args, scores, *common, other_ref, out_dir, audit)
        summaries.append(summary)
        if audit_path:
            target = Path(audit_path)
            target.mkdir(parents=True, exist_ok=True)
            within_treatment_keys = {
                r["well_key"] for r in role_rows
                if r["day"] == day and r["role"] == "R" and r["arm_type"] == "treatment"
            }
            changed_scores = {**scores, **{key: scores[key] + 2.0 for key in within_treatment_keys}}
            changed_cross = {key: [score + (2.0 if key[1] != "DMSO" else 0.0) for score in values]
                             for key, values in other_ref.items()}
            changed_audit = {}
            changed = evaluate_day(*args, changed_scores, *common, changed_cross, None, changed_audit)
            assert changed["taus"] == summary["taus"] and changed["s0"] == summary["s0"]
            assert changed["locked_actions_sha256"] == summary["locked_actions_sha256"]
            assert changed_audit["paths_and_actions"] == audit["paths_and_actions"]
            risk_checks = {}
            for key in ("m2_primary_risks_within", "m2_primary_risks_cross9well"):
                before, after = summary[key]["A6-floor"]["mean_B4_32"], changed[key]["A6-floor"]["mean_B4_32"]
                assert abs(before - after) > 1e-6, key
                risk_checks[key] = {"original_a6floor_mean": before, "perturbed_a6floor_mean": after}
            receipt = {"day": day, "shifted_same_day_treatment_reference_wells": len(within_treatment_keys),
                       "treatment_reference_score_shift_per_module": 2.0,
                       "primary_action_sha256": summary["locked_actions_sha256"],
                       "threshold_scale_path_and_action_invariant": True, "risk_checks": risk_checks}
            audit["paths_and_actions"]["reference_invariance_test"] = receipt
            for name, rows in audit.items():
                dest = target / f"{day.lower()}_{name}"
                if isinstance(rows, list):
                    write_tsv(dest.with_suffix(".tsv"), list(rows[0]), rows)
                else:
                    dest.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"{day}: paths and calls invariant under separate reference-only score access", flush=True)
    w2_sum, w3_sum = summaries

    # Compact printed report
    for label, s in [("W2 (Primary)", w2_sum), ("W3 (Confirmation)", w3_sum)]:
        print(f"\n--- {label} (s0={s['s0']}, taus={[round(x,4) for x in s['taus']]}) ---")
        print("  Init actions s0:", s["init_actions_s0"], "| s1:", s["init_actions_s1"])
        print("  Ref diag:", {k: round(v, 4) for k, v in s["ref_diagnostics"].items()})
        print("  Floor stats A6-floor:", s["floor_stats_q0"]["A6-floor"])
        m1 = s["m1_estimands"]
        print(f"  M1 pred (NTC-Trt pp med): single={m1['single_target_pred_ntc_minus_trt_pp_median']:+.2f} ({m1['single_target_pred_pct_favor_trt']:.1f}% trt), mean5={m1['mean5_pred_ntc_minus_trt_pp_median']:+.2f} ({m1['mean5_pred_pct_favor_ntc']:.1f}% NTC), zero={m1['zerosum_pred_ntc_minus_trt_pp_median']:+.2f}, m* med={m1['m_star_median']:.0f}")
        print(f"  M1 actual R err reduction: withinR mean5={m1['within_day_R_mean5_pct_favor_ntc']:.1f}% NTC | cross9R mean5={m1['cross_day_9well_R_mean5_pct_favor_ntc']:.1f}% NTC (single cross9R={m1['cross_day_9well_R_single_pct_favor_trt']:.1f}% trt)")
        for rname in ["within_primary_4tau", "within_narrow_2tau", "within_flat", "within_hard", "within_t_df2", "cross_day_9well_4tau", "cross_day_9well_hard"]:
            c = s["m2_contrasts_by_ref"][rname]
            print(f"  M2 [{rname:22s}]: A6f-B0={c['A6floor_minus_B0']:+.4f} | A6f-Eq={c['A6floor_minus_Equal']:+.4f} | A6f-A4f={c['A6floor_minus_A4floor']:+.4f} | A6f-A6={c['A6floor_minus_A6']:+.4f} | A6-B0={c['A6_minus_B0']:+.4f}")
        for rname in ["within_primary_4tau", "cross_day_9well_4tau"]:
            f0 = s["m2_factorial_summary"][rname]["primary_q0"]
            print(f"  Factorial [{rname:20s}] q0: D00={f0['D00']:+.4f}, D01={f0['D01']:+.4f}, D10={f0['D10']:+.4f}, D11={f0['D11']:+.4f} | path={f0['path_comp']:+.4f}, term={f0['term_comp']:+.4f}, inter={f0['interaction']:+.4f}")
            print(f"    alt8 D00 med[min,max]={ [round(x,4) for x in s['m2_factorial_summary'][rname]['alt8_D00_median_minmax']] } | term_chg={ [round(x,4) for x in s['m2_factorial_summary'][rname]['alt8_fixed_path_term_change_median_minmax']] }")
            m3b8 = s["m3_transitions_and_shapley"][rname]["B8"]
            print(f"    M3 B8 [{rname:20s}] net={m3b8['net_diff']:+.4f}, shapley={ {k: round(v,4) for k,v in m3b8['shapley'].items()} }")


if __name__ == "__main__":
    main()
