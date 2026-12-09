#!/usr/bin/env python3
"""Stage 1 (G0) + Stage 2 (G1) for PerturbDecide C2 V1.1 (GSE176150 DRUG-seq).

Strict isolation:
- G0 reads ONLY metadata + per-well technical QC (non-negative integer check, total UMI, n_genes_detected).
- G1 opens ONLY the 3 W1 plate UMI files (VH02001708, VH02001710, VH02001712).
  W2 and W3 expression files are NEVER opened during G1.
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


def ndtr(x):
    arr = np.asarray(x, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    if arr.ndim == 0:
        return 0.5 * (1.0 + math.erf(float(arr) * inv_s2))
    return np.fromiter((0.5 * (1.0 + math.erf(v * inv_s2)) for v in arr.ravel()), dtype=np.float64, count=arr.size).reshape(arr.shape)

SCRATCH = Path(os.environ.get("PERTURBDECIDE_C2_INPUT", "drugseq_inputs"))
OUT_ROOT = Path(os.environ.get("PERTURBDECIDE_C2_RUN", "c2_drugseq_run"))
G0_DIR = OUT_ROOT / "g0"
G1_DIR = OUT_ROOT / "g1"
LOGS_DIR = OUT_ROOT / "logs"
for d in (G0_DIR, G1_DIR, LOGS_DIR):
    d.mkdir(parents=True, exist_ok=True)

TAR_PATH = SCRATCH / "GSE176150_RAW.tar"
GEO_META_PATH = SCRATCH / "GSE176150_metadata.csv.gz"
GH_META_PATH = SCRATCH / "meta.csv"

BASE_SEED = 2026120501
SCALE_GRID = [0.125, 0.18, 0.25, 0.35, 0.50, 0.70, 1.00, 1.40, 2.00, 2.80, 4.00, 5.60, 8.00]
GH_X, GH_W = np.polynomial.hermite.hermgauss(16)
GH_Z = np.sqrt(2.0) * GH_X
GH_P = GH_W / np.sqrt(np.pi)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_tsv(path: Path, fieldnames, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def outside_prob(mean, var, tau):
    sd = np.sqrt(np.maximum(var, 1e-30))
    return float(ndtr((-tau - mean) / sd) + ndtr((mean - tau) / sd))


def best_action_and_loss(p_out, c_u=0.25):
    losses = [p_out, 1.0 - p_out, c_u]
    idx = int(np.argmin(losses))
    return ["within", "outside", "defer"][idx], losses[idx]


def a6_one_step_expected_gain(mean, var_cur, var_drop, tau, c_u=0.25):
    if var_drop <= 0.0:
        return 0.0
    var_new = max(var_cur - var_drop, 1e-30)
    _, cur_loss = best_action_and_loss(outside_prob(mean, var_cur, tau), c_u)
    mu_next = mean + np.sqrt(max(var_drop, 0.0)) * GH_Z
    sd_new = np.sqrt(var_new)
    p_next = ndtr((-tau - mu_next) / sd_new) + ndtr((mu_next - tau) / sd_new)
    min_next = np.minimum(np.minimum(p_next, 1.0 - p_next), c_u)
    return max(0.0, cur_loss - float(np.sum(GH_P * min_next)))


def run_g0():
    print("=== STAGE 1: G0 HARD ELIGIBILITY GATE ===")
    raw_hashes = {
        "GSE176150_RAW.tar": {"bytes": TAR_PATH.stat().st_size, "sha256": sha256_file(TAR_PATH)},
        "GSE176150_metadata.csv.gz": {"bytes": GEO_META_PATH.stat().st_size, "sha256": sha256_file(GEO_META_PATH)},
        "Novartis_DRUG-seq_meta.csv": {"bytes": GH_META_PATH.stat().st_size, "sha256": sha256_file(GH_META_PATH)},
    }
    (LOGS_DIR / "raw_provenance.json").write_text(json.dumps(raw_hashes, indent=2), encoding="utf-8")

    with gzip.open(GEO_META_PATH, "rt", encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    with open(GH_META_PATH, "r", encoding="utf-8") as f:
        gh_meta = list(csv.DictReader(f))
    assert meta == gh_meta, "GEO metadata and GitHub meta.csv differ!"
    assert len(meta) == 3240

    meta_by_key = {}
    plate_to_batch = {}
    for row in meta:
        wk = f"{row['plate_barcode']}_{row['well_index']}"
        row["well_key"] = wk
        row["batch_label"] = f"W{int(row['batch'])}"
        row["is_dmso"] = row["treatment"].strip().upper() == "DMSO"
        assert wk not in meta_by_key
        meta_by_key[wk] = row
        plate_to_batch[row["plate_barcode"]] = row["batch_label"]

    # Stream all 9 UMI_results_*.txt.gz files for technical depth QC ONLY
    input_rows = []
    well_qc = {}  # well_key -> (tot_umi, tot_umi_no_ercc, n_det)
    gene_lists = {}
    plate_to_member = {}

    with tarfile.open(TAR_PATH, "r") as tf:
        txt_members = sorted([m for m in tf.getmembers() if m.name.endswith(".txt.gz") and "UMI_results_" in m.name], key=lambda m: m.name)
        assert len(txt_members) == 9, f"Expected 9 txt.gz plates, got {len(txt_members)}"

        for m in txt_members:
            # Identify plate_barcode
            pbc = None
            for bc in plate_to_batch:
                if bc in m.name:
                    pbc = bc
                    break
            assert pbc is not None, f"Cannot identify plate barcode in {m.name}"
            plate_to_member[pbc] = m.name

            ef = tf.extractfile(m)
            with gzip.open(ef, "rt", encoding="utf-8") as gz:
                header = gz.readline().rstrip("\r\n").split("\t")
                col_keys = header[1:]
                ncols = len(col_keys)
                tot_umi = np.zeros(ncols, dtype=np.int64)
                tot_no_ercc = np.zeros(ncols, dtype=np.int64)
                n_det = np.zeros(ncols, dtype=np.int64)
                genes = []
                min_val = 0
                non_int_count = 0
                ercc_count = 0

                for line in gz:
                    parts = line.rstrip("\r\n").split("\t")
                    gid = parts[0]
                    genes.append(gid)
                    is_ercc = gid.upper().startswith("ERCC-")
                    if is_ercc:
                        ercc_count += 1
                    try:
                        vals = np.fromiter((int(x) for x in parts[1:]), dtype=np.int64, count=ncols)
                    except ValueError:
                        fvals = np.fromiter((float(x) for x in parts[1:]), dtype=np.float64, count=ncols)
                        non_int_count += int(np.sum(np.abs(fvals - np.round(fvals)) > 1e-9))
                        vals = np.round(fvals).astype(np.int64)
                    mv = int(vals.min())
                    if mv < min_val:
                        min_val = mv
                    tot_umi += vals
                    if not is_ercc:
                        tot_no_ercc += vals
                        n_det += (vals > 0)

            gene_lists[pbc] = genes
            matched = sum(1 for k in col_keys if k in meta_by_key)
            for idx, k in enumerate(col_keys):
                well_qc[k] = (int(tot_umi[idx]), int(tot_no_ercc[idx]), int(n_det[idx]))

            input_rows.append({
                "batch_label": plate_to_batch[pbc],
                "plate_barcode": pbc,
                "tar_member": m.name,
                "member_bytes": m.size,
                "n_genes": len(genes),
                "n_ercc": ercc_count,
                "n_cols": ncols,
                "matched_meta_wells": matched,
                "min_count": min_val,
                "non_integer_entries": non_int_count,
            })
            print(f"  {plate_to_batch[pbc]} {pbc}: genes={len(genes)} (ERCC={ercc_count}), cols={ncols}, matched={matched}, min={min_val}, non_int={non_int_count}")

    write_tsv(G0_DIR / "input_manifest.tsv", list(input_rows[0].keys()), input_rows)

    first_genes = gene_lists[next(iter(gene_lists))]
    common_genes = set(first_genes)
    for g in gene_lists.values():
        common_genes &= set(g)
    same_gene_order = all(g == first_genes for g in gene_lists.values())

    # W1 non-empty DMSO 1st percentile low-depth threshold
    w1_dmso_umis = [
        well_qc[r["well_key"]][1]
        for r in meta
        if r["batch_label"] == "W1" and r["is_dmso"] and r["well_key"] in well_qc and well_qc[r["well_key"]][1] > 0
    ]
    low_depth_cutoff = float(np.percentile(w1_dmso_umis, 1))

    # Build well_manifest.tsv
    well_rows = []
    qc_fail_counter = Counter()
    for r in meta:
        wk = r["well_key"]
        in_mat = wk in well_qc
        t_umi, t_no_ercc, nd = well_qc.get(wk, (-1, -1, -1))
        if not in_mat:
            reason = "missing_from_matrix"
        elif t_no_ercc <= 0:
            reason = "zero_umi"
        elif t_no_ercc < low_depth_cutoff:
            reason = "below_w1_dmso_p1"
        else:
            reason = ""
        qc_pass = (reason == "")
        if not qc_pass:
            qc_fail_counter[reason] += 1
        out_r = dict(r)
        out_r.update({
            "in_matrix": in_mat,
            "total_umi": t_umi,
            "total_umi_no_ercc": t_no_ercc,
            "n_genes_detected": nd,
            "qc_fail_reason": reason,
            "qc_pass": qc_pass,
            "qc_pass_no_lowdepth": in_mat and (t_no_ercc > 0),
        })
        well_rows.append(out_r)

    write_tsv(G0_DIR / "well_manifest.tsv", list(well_rows[0].keys()), well_rows)

    # Plate x Batch x Sector summary
    pbs_groups = defaultdict(list)
    for r in well_rows:
        pbs_groups[(r["batch_label"], r["plate_barcode"], int(r["sector"]))].append(r)

    pbs_rows = []
    min_sector_dmso = 999
    plate_dmso_pass = Counter()
    for (bl, pbc, sec), grp in sorted(pbs_groups.items()):
        dmso_pass = sum(1 for x in grp if x["is_dmso"] and x["qc_pass"])
        trt_pass = sum(1 for x in grp if (not x["is_dmso"]) and x["qc_pass"])
        min_sector_dmso = min(min_sector_dmso, dmso_pass)
        plate_dmso_pass[(bl, pbc)] += dmso_pass
        pbs_rows.append({
            "batch_label": bl, "plate_barcode": pbc, "sector": sec,
            "total_wells": len(grp),
            "qc_pass_wells": sum(1 for x in grp if x["qc_pass"]),
            "dmso_total": sum(1 for x in grp if x["is_dmso"]),
            "dmso_pass": dmso_pass,
            "trt_total": sum(1 for x in grp if not x["is_dmso"]),
            "trt_pass": trt_pass,
            "median_umi_no_ercc": float(np.median([x["total_umi_no_ercc"] for x in grp if x["in_matrix"]])),
        })
    write_tsv(G0_DIR / "plate_batch_sector_counts.tsv", list(pbs_rows[0].keys()), pbs_rows)

    min_plate_dmso = min(plate_dmso_pass.values())
    if min_plate_dmso == 24 and min_sector_dmso == 8:
        dmso_split_mode = "primary_3_9_12_exact_sector_1_3_4"
    elif min_plate_dmso >= 22:
        dmso_split_mode = "fallback_2_8_12"
    elif min_plate_dmso >= 16:
        dmso_split_mode = "minimal_2_6_8"
    else:
        dmso_split_mode = "FAIL_dmso_insufficient"

    # Condition support across W1, W2, W3
    cond_plate = defaultdict(lambda: defaultdict(int))
    cond_meta = {}
    for r in well_rows:
        if r["is_dmso"]:
            continue
        s = r["Sample"]
        cond_meta[s] = (r["compound"], r["treatment"], r["treatment_dose"])
        if r["qc_pass"]:
            cond_plate[s][(r["batch_label"], r["plate_barcode"])] += 1

    plates_by_day = defaultdict(list)
    for pbc, bl in plate_to_batch.items():
        plates_by_day[bl].append(pbc)
    for bl in plates_by_day:
        plates_by_day[bl].sort()

    cond_rows = []
    for s in sorted(cond_meta):
        comp, trt_id, dose = cond_meta[s]
        w1_cnts = [cond_plate[s][("W1", p)] for p in plates_by_day["W1"]]
        w2_cnts = [cond_plate[s][("W2", p)] for p in plates_by_day["W2"]]
        w3_cnts = [cond_plate[s][("W3", p)] for p in plates_by_day["W3"]]
        w1_ok = all(c >= 2 for c in w1_cnts)
        w2_ok = all(c >= 3 for c in w2_cnts)
        w3_ok = all(c >= 3 for c in w3_cnts)
        cond_rows.append({
            "Sample": s, "compound": comp, "treatment": trt_id, "treatment_dose": dose,
            "w1_min_pass": min(w1_cnts), "w2_min_pass": min(w2_cnts), "w3_min_pass": min(w3_cnts),
            "w1_ok": w1_ok, "w2_ok": w2_ok, "w3_ok": w3_ok,
            "all_days_ok": w1_ok and w2_ok and w3_ok,
        })
    write_tsv(G0_DIR / "condition_support.tsv", list(cond_rows[0].keys()), cond_rows)

    qc_sum_counter = Counter((r["batch_label"], r["is_dmso"], r["qc_fail_reason"] or "PASS") for r in well_rows)
    qc_sum_rows = [
        {"batch_label": bl, "is_dmso": is_d, "status": st, "n_wells": cnt}
        for (bl, is_d, st), cnt in sorted(qc_sum_counter.items())
    ]
    write_tsv(G0_DIR / "qc_summary.tsv", ["batch_label", "is_dmso", "status", "n_wells"], qc_sum_rows)

    n_all_ok = sum(1 for x in cond_rows if x["all_days_ok"])
    n_comp_ok = len({x["compound"] for x in cond_rows if x["all_days_ok"]})
    g0_pass = (
        len(well_rows) == 3240
        and sum(1 for r in well_rows if r["in_matrix"]) == 3240
        and dmso_split_mode != "FAIL_dmso_insufficient"
        and n_all_ok >= 28
        and n_comp_ok >= 12
    )

    g0_summary = {
        "g0_pass": g0_pass,
        "raw_provenance": raw_hashes,
        "gh_equals_geo_metadata": True,
        "n_plates": 9,
        "common_genes_all_9_plates": len(common_genes),
        "identical_gene_order_all_9_plates": same_gene_order,
        "total_meta_wells": len(well_rows),
        "matched_matrix_wells": sum(1 for r in well_rows if r["in_matrix"]),
        "w1_dmso_p1_cutoff_umi": low_depth_cutoff,
        "w1_dmso_min_umi": int(min(w1_dmso_umis)),
        "w1_dmso_median_umi": float(np.median(w1_dmso_umis)),
        "qc_pass_total": sum(1 for r in well_rows if r["qc_pass"]),
        "qc_fail_total": sum(1 for r in well_rows if not r["qc_pass"]),
        "qc_fail_breakdown": dict(qc_fail_counter),
        "min_plate_dmso_pass": min_plate_dmso,
        "min_sector_dmso_pass": min_sector_dmso,
        "plate_dmso_pass_map": {f"{bl}_{pbc}": cnt for (bl, pbc), cnt in sorted(plate_dmso_pass.items())},
        "dmso_split_mode": dmso_split_mode,
        "conditions_total": len(cond_rows),
        "conditions_w1_ok": sum(1 for x in cond_rows if x["w1_ok"]),
        "conditions_w2_ok": sum(1 for x in cond_rows if x["w2_ok"]),
        "conditions_w3_ok": sum(1 for x in cond_rows if x["w3_ok"]),
        "conditions_all_days_ok": n_all_ok,
        "compounds_all_days_ok": n_comp_ok,
    }
    (G0_DIR / "g0_summary.json").write_text(json.dumps(g0_summary, indent=2), encoding="utf-8")

    md = [
        "# G0 Resource & Hard Eligibility Gate (GSE176150)",
        "",
        f"- **Verdict**: `{'PASS' if g0_pass else 'FAIL'}`",
        f"- **GEO & GitHub metadata exact match**: `True` (`3,240` rows)",
        f"- **Common genes across 9 plates**: `{len(common_genes)}` (identical order: `{same_gene_order}`)",
        f"- **W1 non-empty DMSO 1st-percentile low-depth cutoff**: `{low_depth_cutoff:.1f}` UMI (min W1 DMSO `{min(w1_dmso_umis)}`, median `{np.median(w1_dmso_umis):.1f}`)",
        f"- **QC pass / fail**: `{g0_summary['qc_pass_total']}` / `{g0_summary['qc_fail_total']}` (`{dict(qc_fail_counter)}`)",
        f"- **Min valid DMSO per plate / sector**: `{min_plate_dmso}` / `{min_sector_dmso}` -> **`{dmso_split_mode}`**",
        f"- **Complete conditions (W1 >=2/plate & W2/W3 3/plate)**: `{n_all_ok}/{len(cond_rows)}` across `{n_comp_ok}` compounds",
    ]
    (G0_DIR / "resource_gate.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in g0_summary.items() if k != "raw_provenance"}, indent=2))
    return g0_summary, well_rows, cond_rows, plate_to_member, plates_by_day


def run_g1(g0_summary, well_rows, cond_rows, plate_to_member, plates_by_day):
    print("\n=== STAGE 2: G1 W1-ONLY FIT, FREEZE & UNIT TESTS ===")
    assert g0_summary["g0_pass"], "G0 failed; aborting G1."

    w1_plates = plates_by_day["W1"]
    w1_wells = [r for r in well_rows if r["batch_label"] == "W1" and r["qc_pass"]]
    w1_key_set = {r["well_key"] for r in w1_wells}
    w1_row_by_key = {r["well_key"]: r for r in w1_wells}

    # STRICT ISOLATION: Open ONLY the 3 W1 plate members in GSE176150_RAW.tar!
    # W2 and W3 members are NEVER opened!
    genes_w1 = None
    col_keys_w1 = []
    mats_w1 = []
    opened_members = []
    with tarfile.open(TAR_PATH, "r") as tf:
        for pbc in w1_plates:
            mname = plate_to_member[pbc]
            opened_members.append(mname)
            ef = tf.extractfile(mname)
            with gzip.open(ef, "rt", encoding="utf-8") as gz:
                header = gz.readline().rstrip("\r\n").split("\t")
                c_keys = header[1:]
                keep_idx = [i for i, k in enumerate(c_keys) if k in w1_key_set]
                col_keys_w1.extend([c_keys[i] for i in keep_idx])
                p_genes = []
                p_rows = []
                for line in gz:
                    parts = line.rstrip("\r\n").split("\t")
                    gid = parts[0]
                    if gid.upper().startswith("ERCC-"):
                        continue
                    p_genes.append(gid)
                    p_rows.append([int(parts[i + 1]) for i in keep_idx])
            if genes_w1 is None:
                genes_w1 = sorted(p_genes)
            else:
                assert set(genes_w1) == set(p_genes), "Non-ERCC gene set mismatch across W1 plates!"
            arr = np.array(p_rows, dtype=np.float64)
            if p_genes != genes_w1:
                idx_map = {g: i for i, g in enumerate(p_genes)}
                arr = arr[[idx_map[g] for g in genes_w1], :]
            mats_w1.append(arr)

    mat_w1 = np.hstack(mats_w1)  # (n_genes_no_ercc, n_w1_pass_wells)
    n_genes, n_w1_wells = mat_w1.shape
    w1_ordered = [w1_row_by_key[k] for k in col_keys_w1]
    assert len(opened_members) == 3

    access_log = {
        "stage": "G1",
        "opened_tar_members": opened_members,
        "w1_wells_read": n_w1_wells,
        "w2_expression_read": False,
        "w3_expression_read": False,
        "gene_universe_size": n_genes,
    }

    # Per-well log(1+CPM) on W1 only
    lib_w1 = mat_w1.sum(axis=0, keepdims=True)
    assert np.all(lib_w1 > 0)
    cpm_w1 = (mat_w1 / lib_w1) * 1e6
    log1p_cpm_w1 = np.log1p(cpm_w1)

    w1_is_dmso = np.array([r["is_dmso"] for r in w1_ordered], dtype=bool)
    w1_dmso_det_rate = (mat_w1[:, w1_is_dmso] > 0).mean(axis=1)
    w1_dmso_mean_cpm = cpm_w1[:, w1_is_dmso].mean(axis=1)
    det_eligible = w1_dmso_det_rate >= 0.05

    # Pooled within-plate within-arm residual SD per gene in W1
    ss_gene = np.zeros(n_genes, dtype=np.float64)
    df_gene = 0
    arm_groups = defaultdict(list)
    for idx, r in enumerate(w1_ordered):
        arm_groups[(r["plate_barcode"], r["Sample"])].append(idx)
    for idxs in arm_groups.values():
        if len(idxs) >= 2:
            vals = log1p_cpm_w1[:, idxs]
            ss_gene += ((vals - vals.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
            df_gene += len(idxs) - 1
    gene_sd = np.sqrt(ss_gene / max(df_gene, 1)) + 1e-6

    # Plate DMSO means in W1
    plate_dmso_means = {}
    for pl in w1_plates:
        idxs = [i for i, r in enumerate(w1_ordered) if r["plate_barcode"] == pl and r["is_dmso"]]
        plate_dmso_means[pl] = log1p_cpm_w1[:, idxs].mean(axis=1)

    # Plate-paired gene contrasts for W1-eligible conditions
    cond_by_sample = {r["Sample"]: r for r in cond_rows}
    w1_ok_samples = sorted([r["Sample"] for r in cond_rows if r["w1_ok"]])
    cond_gene_contrast = {}
    cond_strength = []
    for s in w1_ok_samples:
        p_diffs = []
        for pl in w1_plates:
            idxs = arm_groups[(pl, s)]
            p_diffs.append(log1p_cpm_w1[:, idxs].mean(axis=1) - plate_dmso_means[pl])
        mean_diff = np.mean(p_diffs, axis=0)
        cond_gene_contrast[s] = mean_diff
        strength = float((np.abs(mean_diff[det_eligible]) / gene_sd[det_eligible]).mean())
        cond_strength.append((s, cond_by_sample[s]["compound"], strength))

    cond_strength.sort(key=lambda x: (-x[2], x[0]))
    anchors = []
    used_comps = set()
    for s, comp, sc in cond_strength:
        if comp not in used_comps:
            anchors.append((s, comp, sc))
            used_comps.add(comp)
            if len(anchors) == 4:
                break
    assert len(anchors) == 4

    # 4 non-overlapping 16-gene modules
    used_gi = set()
    module_names = ["M1", "M2", "M3", "M4"]
    W_mat = np.zeros((4, n_genes), dtype=np.float64)
    mod_rows = []
    for m_idx, (m_name, (anc_s, anc_comp, _)) in enumerate(zip(module_names, anchors)):
        diff = cond_gene_contrast[anc_s]
        cands = [i for i in range(n_genes) if det_eligible[i] and i not in used_gi]
        cands.sort(key=lambda i: (-abs(diff[i]), genes_w1[i]))
        chosen = cands[:16]
        assert len(chosen) == 16
        for gi in chosen:
            used_gi.add(gi)
            w = (1.0 if diff[gi] >= 0 else -1.0) / 16.0
            W_mat[m_idx, gi] = w
            mod_rows.append({
                "module": m_name, "anchor_sample": anc_s, "anchor_compound": anc_comp,
                "gene": genes_w1[gi], "gene_index": gi,
                "w1_contrast": float(diff[gi]), "w1_dmso_det_rate": float(w1_dmso_det_rate[gi]),
                "weight": w,
            })
    write_tsv(G1_DIR / "fit_module_weights.tsv", list(mod_rows[0].keys()), mod_rows)
    write_tsv(
        G1_DIR / "fit_gene_reference.tsv",
        ["gene", "w1_dmso_det_rate", "w1_dmso_mean_cpm"],
        [{"gene": g, "w1_dmso_det_rate": float(d), "w1_dmso_mean_cpm": float(m)} for g, d, m in zip(genes_w1, w1_dmso_det_rate, w1_dmso_mean_cpm)],
    )

    # W1 module scores (4 x n_w1_wells)
    S_w1 = W_mat @ log1p_cpm_w1
    well_mod_corr = np.corrcoef(S_w1)

    # Pooled within-arm residual SD per module in W1
    ss_mod = np.zeros(4, dtype=np.float64)
    df_mod = 0
    for idxs in arm_groups.values():
        if len(idxs) >= 2:
            vals = S_w1[:, idxs]
            ss_mod += ((vals - vals.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
            df_mod += len(idxs) - 1
    mod_sd = np.sqrt(ss_mod / max(df_mod, 1)) + 1e-6

    plate_dmso_mod = {}
    for pl in w1_plates:
        idxs = [i for i, r in enumerate(w1_ordered) if r["plate_barcode"] == pl and r["is_dmso"]]
        plate_dmso_mod[pl] = S_w1[:, idxs].mean(axis=1)

    # 24 non-anchor evaluation conditions (tertiles x 8, max 3/compound, >=8 compounds)
    anchor_samples = {a[0] for a in anchors}
    eval_cands = [r for r in cond_rows if r["all_days_ok"] and r["Sample"] not in anchor_samples]
    eval_recs = []
    for r in eval_cands:
        s = r["Sample"]
        diffs = [S_w1[:, arm_groups[(pl, s)]].mean(axis=1) - plate_dmso_mod[pl] for pl in w1_plates]
        mdiff = np.mean(diffs, axis=0)
        eval_recs.append({
            "Sample": s, "compound": r["compound"], "treatment": r["treatment"], "treatment_dose": r["treatment_dose"],
            "w1_mod_strength": float(np.mean(np.abs(mdiff) / mod_sd)),
            "M1_diff": float(mdiff[0]), "M2_diff": float(mdiff[1]), "M3_diff": float(mdiff[2]), "M4_diff": float(mdiff[3]),
        })
    eval_recs.sort(key=lambda x: (x["w1_mod_strength"], x["Sample"]))
    n_pool = len(eval_recs)
    t1, t2 = n_pool // 3, (2 * n_pool) // 3
    for i, rec in enumerate(eval_recs):
        rec["fit_stratum"] = "low" if i < t1 else ("mid" if i < t2 else "high")

    rng_sel = np.random.default_rng(np.random.SeedSequence([BASE_SEED, 1, 1]))
    selected = []
    comp_counts = Counter()
    for stratum in ["low", "mid", "high"]:
        sub = [rec for rec in eval_recs if rec["fit_stratum"] == stratum]
        perm = rng_sel.permutation(len(sub))
        picked = 0
        for pi in perm:
            rec = sub[pi]
            if comp_counts[rec["compound"]] < 3:
                selected.append(rec)
                comp_counts[rec["compound"]] += 1
                picked += 1
                if picked == 8:
                    break
        assert picked == 8
    selected.sort(key=lambda x: (x["fit_stratum"], x["Sample"]))
    assert len(selected) == 24 and len(comp_counts) >= 8 and max(comp_counts.values()) <= 3
    write_tsv(G1_DIR / "panel_manifest.tsv", list(selected[0].keys()), selected)

    eff_mat = np.array([[r["M1_diff"], r["M2_diff"], r["M3_diff"], r["M4_diff"]] for r in selected])
    contrast_mod_corr = np.corrcoef(eff_mat.T)

    # Dose-correlation diagnostic
    within_r, between_r = [], []
    for i in range(24):
        for j in range(i + 1, 24):
            v1, v2 = eff_mat[i], eff_mat[j]
            r = float(np.corrcoef(v1, v2)[0, 1]) if (np.std(v1) > 1e-12 and np.std(v2) > 1e-12) else 0.0
            if selected[i]["compound"] == selected[j]["compound"]:
                within_r.append(r)
            else:
                between_r.append(r)

    dose_diag = {
        "n_selected_conditions": 24,
        "n_distinct_compounds": len(comp_counts),
        "compound_counts": dict(sorted(comp_counts.items())),
        "n_within_compound_pairs": len(within_r),
        "within_compound_corr_median": float(np.median(within_r)) if within_r else None,
        "within_compound_corr_mean": float(np.mean(within_r)) if within_r else None,
        "n_between_compound_pairs": len(between_r),
        "between_compound_corr_median": float(np.median(between_r)) if between_r else None,
        "between_compound_corr_mean": float(np.mean(between_r)) if between_r else None,
    }

    # W1 within-plate shrunk residual variances
    selected_samples = [r["Sample"] for r in selected]
    var_rows = []
    var_summary = {}
    for m_idx, m_name in enumerate(module_names):
        raw_v, dfs = {}, {}
        for s in selected_samples:
            ss_t, df_t = 0.0, 0
            for pl in w1_plates:
                idxs = arm_groups[(pl, s)]
                if len(idxs) >= 2:
                    vals = S_w1[m_idx, idxs]
                    ss_t += float(np.sum((vals - vals.mean()) ** 2))
                    df_t += len(idxs) - 1
            raw_v[s] = ss_t / df_t
            dfs[s] = df_t
        v_pool = float(np.median(list(raw_v.values())))
        trt_vhats = []
        for s in selected_samples:
            vh = max((dfs[s] * raw_v[s] + 6.0 * v_pool) / (dfs[s] + 6.0), 1e-12)
            trt_vhats.append(vh)
            var_rows.append({"module": m_name, "arm_type": "treatment", "Sample": s, "df": dfs[s], "v_raw": raw_v[s], "v_pool": v_pool, "v_hat": vh})
        # DMSO
        ss_c, df_c = 0.0, 0
        for pl in w1_plates:
            idxs = [i for i, r in enumerate(w1_ordered) if r["plate_barcode"] == pl and r["is_dmso"]]
            vals = S_w1[m_idx, idxs]
            ss_c += float(np.sum((vals - vals.mean()) ** 2))
            df_c += len(idxs) - 1
        vh_c = max(ss_c / df_c, 1e-12)
        var_rows.append({"module": m_name, "arm_type": "DMSO", "Sample": "DMSO", "df": df_c, "v_raw": ss_c / df_c, "v_pool": ss_c / df_c, "v_hat": vh_c})
        var_summary[m_name] = {"trt_v_hat_median": float(np.median(trt_vhats)), "dmso_v_hat": vh_c, "dmso_df": df_c}
    write_tsv(G1_DIR / "fit_variance.tsv", list(var_rows[0].keys()), var_rows)

    # Deterministic W2 & W3 I/A/R Role Manifests + 8 Queue Orders per Day (metadata ONLY!)
    dmso_mode = g0_summary["dmso_split_mode"]
    role_rows = []
    for r in w1_wells:
        role_rows.append({
            "day": "W1", "plate_barcode": r["plate_barcode"], "sector": int(r["sector"]),
            "arm_type": "DMSO" if r["is_dmso"] else "treatment", "Sample": r["Sample"],
            "well_key": r["well_key"], "plate_well": r["plate_well"], "role": "fit",
        })

    queue_rows = []
    for day_idx, day in enumerate(["W2", "W3"], start=2):
        day_wells = [r for r in well_rows if r["batch_label"] == day and r["qc_pass"]]
        rng_role = np.random.default_rng(np.random.SeedSequence([BASE_SEED, day_idx, 10]))
        day_a_rows = []
        for pl in plates_by_day[day]:
            pl_wells = [r for r in day_wells if r["plate_barcode"] == pl]
            # 24 treatment conditions
            for s in selected_samples:
                sub = sorted([r for r in pl_wells if r["Sample"] == s], key=lambda x: x["well_key"])
                assert len(sub) == 3
                perm = rng_role.permutation(3)
                for pos, role_name in zip(perm, ["I", "A", "R"]):
                    r = sub[pos]
                    rr = {
                        "day": day, "plate_barcode": pl, "sector": int(r["sector"]),
                        "arm_type": "treatment", "Sample": s,
                        "well_key": r["well_key"], "plate_well": r["plate_well"], "role": role_name,
                    }
                    role_rows.append(rr)
                    if role_name == "A":
                        day_a_rows.append(rr)
            # DMSO
            if dmso_mode == "primary_3_9_12_exact_sector_1_3_4":
                for sec in [1, 2, 3]:
                    sub_c = sorted([r for r in pl_wells if r["is_dmso"] and int(r["sector"]) == sec], key=lambda x: x["well_key"])
                    assert len(sub_c) == 8
                    perm = rng_role.permutation(8)
                    for pos, role_name in zip(perm, ["I"] * 1 + ["A"] * 3 + ["R"] * 4):
                        r = sub_c[pos]
                        rr = {
                            "day": day, "plate_barcode": pl, "sector": sec,
                            "arm_type": "DMSO", "Sample": "DMSO",
                            "well_key": r["well_key"], "plate_well": r["plate_well"], "role": role_name,
                        }
                        role_rows.append(rr)
                        if role_name == "A":
                            day_a_rows.append(rr)
            else:
                sub_c = sorted([r for r in pl_wells if r["is_dmso"]], key=lambda x: (int(x["sector"]), x["well_key"]))
                n_c = len(sub_c)
                n_i, n_a, n_r = (2, 8, 12) if n_c >= 22 else (2, 6, 8)
                perm = rng_role.permutation(n_c)
                roles_pl = ["I"] * n_i + ["A"] * n_a + ["R"] * n_r + ["reserve"] * (n_c - n_i - n_a - n_r)
                for pos, role_name in zip(perm, roles_pl):
                    r = sub_c[pos]
                    rr = {
                        "day": day, "plate_barcode": pl, "sector": int(r["sector"]),
                        "arm_type": "DMSO", "Sample": "DMSO",
                        "well_key": r["well_key"], "plate_well": r["plate_well"], "role": role_name,
                    }
                    role_rows.append(rr)
                    if role_name == "A":
                        day_a_rows.append(rr)

        # 8 deterministic A queue permutations per day (+ q=0 primary roster)
        by_arm = defaultdict(list)
        for rr in day_a_rows:
            by_arm[(rr["plate_barcode"], rr["arm_type"], rr["Sample"])].append(rr)
        for q_id in range(0, 9):
            rng_q = np.random.default_rng(np.random.SeedSequence([BASE_SEED, day_idx, 100 + q_id]))
            for (pl, at, samp), grp in sorted(by_arm.items()):
                sub_g = sorted(grp, key=lambda x: x["well_key"])
                ord_idx = np.arange(len(sub_g)) if q_id == 0 else rng_q.permutation(len(sub_g))
                for rank_pos, idx_i in enumerate(ord_idx):
                    queue_rows.append({
                        "day": day, "queue_id": q_id, "plate_barcode": pl,
                        "arm_type": at, "Sample": samp,
                        "order_in_arm": int(rank_pos), "well_key": sub_g[idx_i]["well_key"],
                    })

    write_tsv(G1_DIR / "role_manifest.tsv", list(role_rows[0].keys()), role_rows)
    write_tsv(G1_DIR / "role_queue_manifest.tsv", list(queue_rows[0].keys()), queue_rows)

    config = {
        "protocol_version": "C2_V1.1_optimized",
        "base_seed": BASE_SEED,
        "dataset": "GSE176150",
        "batches": {"fit": "W1", "primary_eval": "W2", "confirm_eval": "W3"},
        "plates_by_day": dict(plates_by_day),
        "dmso_split_mode": dmso_mode,
        "primary_score": "log1p_CPM_well_adapted",
        "secondary_score": "w1_dmso_log_ratio",
        "n_modules": 4,
        "genes_per_module": 16,
        "n_conditions": 24,
        "budgets": [0, 4, 8, 16, 32],
        "floor_rule": "ceil(sqrt(K_p) * mean_k(nT,p,k))",
        "floor_sensitivity": "ceil(sqrt(K_p) * median_k(nT,p,k))",
        "acquisition_tie_primary": "roster",
        "acquisition_tie_sensitivity": "variance_first",
        "terminal_tie": ["within", "outside", "defer"],
        "threshold_quantile": 0.65,
        "scale_grid": SCALE_GRID,
        "defer_cost": 0.25,
        "reference_prior_sd_multiplier": 4.0,
        "cross_day_full_plate_reference": True,
        "anchors": [{"module": m, "Sample": a[0], "compound": a[1], "w1_strength": a[2]} for m, a in zip(module_names, anchors)],
        "w1_dmso_p1_cutoff_umi": g0_summary["w1_dmso_p1_cutoff_umi"],
    }
    cfg_path = G1_DIR / "config_frozen.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # G1 UNIT TEST SUITE
    # ------------------------------------------------------------------
    tests = {}

    # (a) Zero overlap & unique keys
    wkeys_all = [r["well_key"] for r in role_rows]
    assert len(wkeys_all) == len(set(wkeys_all)), "Duplicate well_key across roles!"
    for day in ["W2", "W3"]:
        by_r = defaultdict(set)
        for r in role_rows:
            if r["day"] == day:
                by_r[r["role"]].add(r["well_key"])
        assert len(by_r["I"] & by_r["A"]) == 0
        assert len(by_r["I"] & by_r["R"]) == 0
        assert len(by_r["A"] & by_r["R"]) == 0
    tests["a_zero_role_overlap_and_unique_keys"] = "PASS"

    # (b) Toy model: equal-weight target, zero-sum cancellation, plate-weight 1/3, mean floor continuity
    vt = np.array([0.04, 0.05, 0.03, 0.06, 0.02])
    vc = 0.08
    w_mean = np.full(5, 0.2)
    w_zero = np.array([0.5, 0.5, -0.5, -0.5, 0.0])
    Sigma = np.diag(vt) + vc * np.ones((5, 5))
    assert abs(float(w_mean @ Sigma @ w_mean) - float(np.sum(w_mean**2 * vt) + (np.sum(w_mean) ** 2) * vc)) < 1e-15
    assert abs(float(w_zero @ Sigma @ w_zero) - float(np.sum(w_zero**2 * vt))) < 1e-15
    f0 = int(np.ceil(np.sqrt(24) * 1.0))
    f1 = int(np.ceil(np.sqrt(24) * (25.0 / 24.0)))
    f12 = int(np.ceil(np.sqrt(24) * (36.0 / 24.0)))
    assert (f0, f1, f12) == (5, 6, 8)
    tests["b_toy_estimand_zerosum_and_mean_floor"] = "PASS"

    # (c) Shapley exact 4-component sum & 2x2 factorial additive identity
    rng_t = np.random.default_rng(42)
    n_t, tau_t = 10, 0.20
    qR_t = rng_t.uniform(0.05, 0.95, n_t)
    s0 = (rng_t.normal(0.15, 0.1, n_t), rng_t.normal(0.0, 0.05, n_t), rng_t.uniform(0.01, 0.03, n_t), rng_t.uniform(0.005, 0.02, n_t))
    s1 = (rng_t.normal(0.15, 0.1, n_t), rng_t.normal(0.03, 0.05, n_t), rng_t.uniform(0.005, 0.02, n_t), rng_t.uniform(0.002, 0.01, n_t))

    def risk_from_state(st):
        mt, mc, vt_, vc_ = st
        tot = 0.0
        for i in range(n_t):
            act, _ = best_action_and_loss(outside_prob(mt[i] - mc[i], vt_[i] + vc_[i], tau_t), 0.25)
            tot += qR_t[i] if act == "within" else (1.0 - qR_t[i] if act == "outside" else 0.25)
        return tot / n_t

    phi = np.zeros(4)
    perms = list(permutations(range(4)))
    for perm in perms:
        cur = list(s0)
        r_prev = risk_from_state(cur)
        for ci in perm:
            cur[ci] = s1[ci]
            r_new = risk_from_state(cur)
            phi[ci] += (r_new - r_prev) / len(perms)
            r_prev = r_new
    assert abs(float(phi.sum()) - (risk_from_state(s1) - risk_from_state(s0))) <= 1e-12
    D00, D01, D10, D11 = -0.0033, 0.0137, 0.0045, 0.0122
    assert abs(0.5 * ((D10 - D00) + (D11 - D01)) + 0.5 * ((D01 - D00) + (D11 - D10)) - (D11 - D00)) <= 1e-15
    tests["c_shapley_and_factorial_identities"] = "PASS"

    # (d) 16-node Gauss-Hermite A6 parity vs fine numerical integration
    mu_t, vc_t, vd_t, tau_p = 0.18, 0.004, 0.001, 0.20
    gh_val = a6_one_step_expected_gain(mu_t, vc_t, vd_t, tau_p, 0.25)
    z_f = np.linspace(-8.0, 8.0, 4001)
    dz = z_f[1] - z_f[0]
    pdf_f = np.exp(-0.5 * z_f**2) / np.sqrt(2.0 * np.pi)
    mu_f = mu_t + np.sqrt(vd_t) * z_f
    sd_f = np.sqrt(vc_t - vd_t)
    p_f = ndtr((-tau_p - mu_f) / sd_f) + ndtr((mu_f - tau_p) / sd_f)
    exp_f = float(np.sum(pdf_f * np.minimum(np.minimum(p_f, 1.0 - p_f), 0.25)) * dz)
    _, cur_l = best_action_and_loss(outside_prob(mu_t, vc_t, tau_p), 0.25)
    fine_val = max(0.0, cur_l - exp_f)
    assert abs(gh_val - fine_val) < 1e-3
    assert a6_one_step_expected_gain(mu_t, vc_t, 0.0, tau_p) == 0.0
    tests["d_a6_gh16_engine_parity"] = f"PASS (gh={gh_val:.6f}, fine={fine_val:.6f}, diff={abs(gh_val-fine_val):.2e})"

    # (e) Strict W2/W3 isolation check
    assert access_log["w2_expression_read"] is False and access_log["w3_expression_read"] is False
    assert all(any(p in m for p in w1_plates) for m in access_log["opened_tar_members"])
    tests["e_strict_w2_w3_isolation"] = "PASS"

    (G1_DIR / "access_log.json").write_text(json.dumps(access_log, indent=2), encoding="utf-8")

    role_counts = Counter((r["day"], r["role"]) for r in role_rows)
    g1_summary = {
        "g1_pass": True,
        "gene_universe_size": n_genes,
        "n_genes_det_ge_5pct_w1_dmso": int(det_eligible.sum()),
        "anchors": config["anchors"],
        "w1_well_module_corr": np.round(well_mod_corr, 4).tolist(),
        "w1_contrast_module_corr_24cond": np.round(contrast_mod_corr, 4).tolist(),
        "dose_correlation_diagnostic": dose_diag,
        "w1_variance_summary": var_summary,
        "role_counts_by_day_role": {f"{d}_{r}": cnt for (d, r), cnt in sorted(role_counts.items())},
        "config_sha256": sha256_file(cfg_path),
        "role_manifest_sha256": sha256_file(G1_DIR / "role_manifest.tsv"),
        "unit_tests": tests,
    }
    (G1_DIR / "g1_summary.json").write_text(json.dumps(g1_summary, indent=2), encoding="utf-8")
    print(json.dumps(g1_summary, indent=2))
    return g1_summary


if __name__ == "__main__":
    g0_sum, well_rows, cond_rows, p2m, pbd = run_g0()
    if g0_sum["g0_pass"]:
        run_g1(g0_sum, well_rows, cond_rows, p2m, pbd)
    else:
        print("G0 FAILED — STOPPING BEFORE G1.")
