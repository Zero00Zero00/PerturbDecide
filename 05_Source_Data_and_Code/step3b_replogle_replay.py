#!/usr/bin/env python3
"""Capture-block replay of locked Replogle experiments."""

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.special import ndtr


NTC = "__ntc__"
PSEUDO = "__ntc_pseudo_treatment__"
SCALES = ("SDI", "log1p_CPM")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def input_path(value):
    path = Path(value).resolve(strict=True)
    forbidden = r"cd[ _.-]*4|e[ _.-]*pool|t[ _.-]*act[ _.-]*48|cf[ _.-]*e(?:$|[^a-z])|ultima"
    if path.suffix.lower() != ".h5ad" or not path.is_file():
        raise ValueError("Use an existing local Replogle .h5ad file")
    if any(re.search(forbidden, str(name), re.I) for name in (Path(value), path)):
        raise ValueError("Input path is outside the admitted Replogle screens")
    return path


def values(node):
    if isinstance(node, h5py.Dataset):
        category_ref = node.attrs.get("categories")
        if isinstance(category_ref, h5py.Reference):
            categories = values(node.file[category_ref])
            codes = node[:]
            if codes.ndim != 1 or not np.issubdtype(codes.dtype, np.integer):
                raise ValueError(f"Invalid legacy AnnData categorical codes at {node.name}")
            if np.any((codes < -1) | (codes >= len(categories))):
                raise ValueError(f"Out-of-range legacy AnnData categorical code at {node.name}")
            labels = np.full(len(codes), None, dtype=object)
            valid = codes >= 0
            labels[valid] = categories[codes[valid]]
            return labels
        return node.asstr()[:] if h5py.check_string_dtype(node.dtype) else node[:]
    if "categories" in node and "codes" in node:
        categories = values(node["categories"])
        codes = node["codes"][:]
        out = np.full(len(codes), None, dtype=object)
        valid = codes >= 0
        out[valid] = categories[codes[valid]]
        return out
    if "values" in node and "mask" in node:
        out = values(node["values"]).astype(object)
        out[node["mask"][:]] = None
        return out
    raise ValueError(f"Unsupported AnnData column encoding at {node.name}")


def as_labels(data):
    return np.array(["" if x is None or str(x).lower() == "nan" else str(x).strip()
                     for x in data], dtype=str)


class Screen:
    def __init__(self, handle, lock):
        self.handle = handle
        self.lock = lock
        obs = handle["obs"]
        columns = {name.casefold(): name for name in obs}
        self.capture = next((columns[c] for c in lock["columns"]["capture"] if c in columns), None)
        if self.capture is None:
            raise ValueError("No candidate .obs capture column found")
        self.blocks = as_labels(values(obs[self.capture]))
        if np.any(self.blocks == ""):
            raise ValueError(f"Missing capture IDs in {self.capture}")
        self.block_names, self.block_ids = np.unique(self.blocks, return_inverse=True)
        self.block_ids = self.block_ids.astype(np.int32)

    def read_targets(self, discovery_blocks):
        columns = {name.casefold(): name for name in self.handle["obs"]}
        discovery = np.isin(self.block_ids, discovery_blocks)
        patterns = self.lock["columns"]
        self.target = None
        for candidate in patterns["target"]:
            if candidate not in columns:
                continue
            name = columns[candidate]
            raw = as_labels(values(self.handle["obs"][name]))
            names, encoded = np.unique(raw, return_inverse=True)
            ntc = np.array([bool(re.match(patterns["ntc_pattern"], s, re.I)) for s in names])
            excluded = np.array([not s or bool(re.search(patterns["exclude_target_pattern"], s, re.I))
                                 or s in (NTC, PSEUDO) for s in names])
            if np.any(ntc[encoded[discovery]]) and np.any((~ntc & ~excluded)[encoded[discovery]]):
                self.target = name
                self.ntc_labels = names[ntc].tolist()
                labels = names.astype(object)
                labels[ntc] = NTC
                labels[excluded & ~ntc] = ""
                self.labels, recode = np.unique(labels, return_inverse=True)
                self.target_ids = recode[encoded].astype(np.int32)
                self.target_index = {name: i for i, name in enumerate(self.labels)}
                return
        raise ValueError("No .obs target column has both recognizable NTC and treatment in discovery blocks")

    def split_ntc(self, rng):
        ntc_id = self.target_index[NTC]
        cell_rows = np.flatnonzero(self.target_ids == ntc_id)
        block = self.block_ids[cell_rows]
        order = np.argsort(block, kind="stable")
        ordered = cell_rows[order]
        groups = np.split(ordered, np.flatnonzero(np.diff(block[order])) + 1)
        pseudo_id = len(self.labels)
        self.target_index[PSEUDO] = pseudo_id
        self.labels = np.append(self.labels, PSEUDO)
        for rows in groups:
            self.target_ids[rng.permutation(rows)[:len(rows) // 2]] = pseudo_id

    def sample(self, blocks, targets, caps, rng, per_block):
        ids = [self.target_index[name] for name in targets if name in self.target_index]
        if not ids:
            return {name: np.empty(0, dtype=np.int64) for name in targets}
        included = np.zeros(len(self.labels), dtype=bool)
        included[ids] = True
        subset = np.flatnonzero(np.isin(self.block_ids, blocks) & included[self.target_ids])
        codes = self.target_ids[subset]
        if per_block:
            codes = codes * len(self.block_names) + self.block_ids[subset]
        order = np.argsort(codes, kind="stable")
        groups = np.split(subset[order], np.flatnonzero(np.diff(codes[order])) + 1)
        by_target = {name: [] for name in targets}
        for rows in groups:
            if not len(rows):
                continue
            name = self.labels[self.target_ids[rows[0]]]
            cap = caps[name]
            positions = rng.choice(len(rows), min(len(rows), cap), replace=False)
            by_target[name].append(rows[positions])
        return {name: np.concatenate(groups) if groups else np.empty(0, dtype=np.int64)
                for name, groups in by_target.items()}

    def count_sources(self, probe):
        handle = self.handle
        preferred = self.lock["normalization"]["raw_layers"]
        layers = list(handle["layers"]) if "layers" in handle else []
        others = [name for name in layers if name not in preferred and
                  not re.search(r"log|norm|scal|correct|imput", name, re.I)]
        sources = [(f"layers/{name}", "var") for name in preferred if name in layers]
        sources += [("raw/X", "raw/var"), ("X", "var")]
        sources += [(f"layers/{name}", "var") for name in others]
        errors = []
        for path, var in sources:
            if path not in handle or var not in handle:
                continue
            try:
                self.matrix = handle[path]
                index_name = handle[var].attrs.get("_index", "_index")
                self.genes = as_labels(values(handle[var][index_name]))
                self.shape = (len(self.block_ids), len(self.genes))
                recorded = self.matrix.shape if isinstance(self.matrix, h5py.Dataset) else self.matrix.attrs["shape"]
                if tuple(recorded) != self.shape:
                    raise ValueError("matrix dimensions disagree with obs/var")
                if len(np.unique(self.genes)) != len(self.genes) or np.any(self.genes == ""):
                    raise ValueError("nonunique or missing feature IDs")
                self.encoding = self.matrix.attrs.get("encoding-type", "array")
                if self.encoding not in ("csr_matrix", "csc_matrix", "array"):
                    raise ValueError(f"unsupported encoding {self.encoding}")
                if self.encoding != "array":
                    self.indptr = self.matrix["indptr"][:].astype(np.int64)
                counts = self.read(np.unique(probe))
                if not np.any(counts.data):
                    raise ValueError("zero-depth count probe")
            except (ValueError, KeyError, TypeError) as error:
                errors.append(f"{path}: {error}")
                continue
            self.source = path
            return
        raise ValueError(f"No raw UMI count source passed discovery checks: {errors}")

    def read(self, rows):
        """Read sorted unique rows. CSR fetches short contiguous spans of nonzeros."""
        matrix = self.matrix
        if self.encoding == "array":
            out = sparse.vstack([sparse.csr_matrix(matrix[rows[i:i + 128], :])
                                 for i in range(0, len(rows), 128)], format="csr")
        elif self.encoding == "csc_matrix":
            # CSC carries row IDs per nonzero. Project each column tile before use.
            row_map = np.full(self.shape[0], -1, dtype=np.int32)
            row_map[rows] = np.arange(len(rows), dtype=np.int32)
            tiles = []
            for start in range(0, self.shape[1], 128):
                stop = min(start + 128, self.shape[1])
                low, high = self.indptr[[start, stop]]
                mapped = row_map[matrix["indices"][low:high]]
                keep = mapped >= 0
                cols = np.repeat(np.arange(stop - start), np.diff(self.indptr[start:stop + 1]))
                tiles.append(sparse.coo_matrix((matrix["data"][low:high][keep],
                                                (mapped[keep], cols[keep])),
                                               shape=(len(rows), stop - start)).tocsc())
            out = sparse.hstack(tiles, format="csr")
        else:
            starts, stops = self.indptr[rows], self.indptr[rows + 1]
            size = stops - starts
            dest = np.r_[0, np.cumsum(size)]
            data = np.empty(dest[-1], dtype=matrix["data"].dtype)
            indices = np.empty(dest[-1], dtype=matrix["indices"].dtype)
            cuts = np.r_[0, np.flatnonzero(starts[1:] - stops[:-1] > 16384) + 1, len(rows)]
            for first, last in zip(cuts[:-1], cuts[1:]):
                # Bound temporary allocations even for dense regions of the CSR stream.
                for left in range(first, last, 512):
                    right = min(left + 512, last)
                    low, high = starts[left], stops[right - 1]
                    take = np.repeat(starts[left:right] - dest[left:right] - low, size[left:right])
                    take += np.arange(dest[left], dest[right])
                    dest_slice = slice(dest[left], dest[right])
                    data[dest_slice] = matrix["data"][low:high][take]
                    indices[dest_slice] = matrix["indices"][low:high][take]
            out = sparse.csr_matrix((data, indices, dest), shape=(len(rows), self.shape[1]))
        data = out.data
        cfg = self.lock["normalization"]
        if (not np.isfinite(data).all() or np.any(data < 0)
                or np.any(data > cfg["max_umi_per_entry"])
                or (data.dtype.kind == "f" and
                    np.any(np.abs(data - np.rint(data)) > cfg["integer_tolerance"]))):
            raise ValueError(f"Noninteger, negative, nonfinite or out-of-range UMI entries in {matrix.name}")
        out.sum_duplicates()
        out.eliminate_zeros()
        return out


def joined_rows(groups):
    return np.unique(np.concatenate(list(groups.values())))


def counts_by_block(screen, rows):
    counts = Counter(screen.blocks[rows])
    return {str(key): int(count) for key, count in sorted(counts.items())}


def row_depth(counts):
    return np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()


def learn_programs(screen, fit, rows, counts, lock):
    cfg = lock["programs"]
    norm = lock["normalization"]
    depth = row_depth(counts)
    scaled = counts.multiply((norm["stabilized_scale"] / (depth + norm["depth_prior_umi"]))[:, None]).tocsr()
    ntc_rows = fit[NTC]
    ntc_rows = ntc_rows[depth[np.searchsorted(rows, ntc_rows)] > 0]
    if len(ntc_rows) < cfg["minimum_fit_target_cells"]:
        raise ValueError("Too few nonzero-depth I-fit NTC cells")
    ntc = scaled[np.searchsorted(rows, ntc_rows)]
    baseline = np.asarray(ntc.mean(axis=0)).ravel()
    detection = np.asarray(ntc.getnnz(axis=0)) / ntc.shape[0]
    pseudo = np.maximum(norm["pseudocount_floor"], norm["pseudocount_baseline_fraction"] * baseline)
    available = detection >= cfg["minimum_fit_ntc_detection"]
    directional, fit_targets = [], []
    for target in (name for name in fit if name != NTC):
        cells = fit[target]
        local = np.searchsorted(rows, cells)
        valid = depth[local] > 0
        cells, local = cells[valid], local[valid]
        if (len(cells) < cfg["minimum_fit_target_cells"] or
                len(np.unique(screen.block_ids[cells])) < cfg["minimum_fit_target_blocks"]):
            continue
        fit_targets.append(target)
        mean = np.asarray(scaled[local].mean(axis=0)).ravel()
        delta = np.log2((mean + pseudo) / (baseline + pseudo))
        support = np.flatnonzero(available)
        if len(directional) < cfg["max_modules"] and len(support) >= cfg["genes_per_module"]:
            idx = support[np.argsort(-np.abs(delta[support]), kind="stable")[:cfg["genes_per_module"]]]
            w = np.where(delta[idx] >= 0, 1.0, -1.0) / len(idx)
            directional.append((f"M{len(directional) + 1}", target, idx, w))
            available[idx] = False
    if len(directional) < 2:
        raise ValueError("I fit could not construct at least two competing modules")
    # Pair similarly expressed detected genes for a fixed, balanced zero-sum comparator.
    anchor_count = cfg["genes_per_module"]
    eligible = np.flatnonzero(detection >= cfg["minimum_fit_ntc_detection"])
    center = np.median(baseline[directional[0][2]])
    zero_idx = eligible[np.argsort(np.abs(baseline[eligible] - center), kind="stable")[:anchor_count]]
    zero_idx = zero_idx[np.argsort(baseline[zero_idx], kind="stable")]
    zero_w = np.tile([1.0, -1.0], anchor_count // 2) / anchor_count
    entries = directional + [("Z", directional[0][1], zero_idx, zero_w)]
    return {key: {"anchor": anchor, "genes": screen.genes[idx].tolist(), "weights": weight.tolist(),
                  "baseline": baseline[idx].tolist(), "pseudocount": pseudo[idx].tolist()}
            for key, anchor, idx, weight in entries}, fit_targets


def score(screen, counts, programs, lock, diagonal=False):
    """Sparse projected transforms, with a small dense cells-by-modules output."""
    index = {gene: i for i, gene in enumerate(screen.genes)}
    cfg = lock["normalization"]
    depth = row_depth(counts)
    modules = {name: entry for name, entry in programs.items()
               if all(gene in index for gene in entry["genes"])}
    if not modules:
        return {scale: {} for scale in SCALES}, {}, depth > 0
    features = sorted({gene for entry in modules.values() for gene in entry["genes"]})
    compact = {gene: j for j, gene in enumerate(features)}
    pseudo = np.ones(len(features))
    scaled = counts[:, [index[gene] for gene in features]].astype(np.float64)
    factor = cfg["stabilized_scale"] / (depth + cfg["depth_prior_umi"])
    cpm_factor = cfg["cpm_scale"] / np.maximum(depth, 1)
    sd = scaled.multiply(factor[:, None]).tocsr()
    cpm = scaled.multiply(cpm_factor[:, None]).tocsr()
    for entry in modules.values():
        pseudo[[compact[g] for g in entry["genes"]]] = entry["pseudocount"]
    sd.data = np.log1p(sd.data / pseudo[sd.indices]) / np.log(2)
    cpm.data = np.log1p(cpm.data)
    results = {scale: {} for scale in SCALES}
    diagonal_data = {scale: {} for scale in SCALES}
    for name, entry in modules.items():
        w = np.asarray(entry["weights"])
        idx = [compact[g] for g in entry["genes"]]
        weights = np.zeros(len(features))
        weights[idx] = w
        baseline = np.dot(np.log2(1 + np.asarray(entry["baseline"]) / pseudo[idx]), w)
        results["SDI"][name] = sd @ weights - baseline
        results["log1p_CPM"][name] = cpm @ weights
        if diagonal:
            # Only the small frozen module panels are materialized for marginal variance.
            diagonal_data["SDI"][name] = sd[:, idx].toarray() * w
            diagonal_data["log1p_CPM"][name] = cpm[:, idx].toarray() * w
    return results, diagonal_data, depth > 0


def split_blocks(screen, lock, rng):
    cfg = lock["split"]
    blocks = rng.permutation(len(screen.block_names))
    n_i = round(len(blocks) * cfg["I"])
    n_a = round(len(blocks) * cfg["A"])
    n_fit = round(n_i * cfg["I_fit_fraction"])
    if len(blocks) - n_i - n_a < cfg["minimum_R_blocks"] or min(n_fit, n_i - n_fit, n_a) < 2:
        raise ValueError("Too few capture blocks for the locked split")
    return {"I_fit": blocks[:n_fit], "I_pilot": blocks[n_fit:n_i],
            "A": blocks[n_i:n_i + n_a], "R": blocks[n_i + n_a:]}


def fit_sample(screen, blocks, lock, rng):
    cfg = lock["programs"]
    in_fit = np.isin(screen.block_ids, blocks)
    block_count = len(screen.block_names)
    codes = screen.target_ids[in_fit] * block_count + screen.block_ids[in_fit]
    per_block = np.bincount(codes, minlength=len(screen.labels) * block_count)
    per_block = per_block.reshape(-1, block_count)
    cells = np.minimum(per_block, cfg["fit_target_cells_per_block"]).sum(axis=1)
    eligible = (cells >= cfg["minimum_fit_target_cells"]) & (
        np.count_nonzero(per_block, axis=1) >= cfg["minimum_fit_target_blocks"])
    idx = np.flatnonzero(eligible & ~np.isin(screen.labels, ["", NTC, PSEUDO]))
    ranked = idx[np.argsort(-cells[idx], kind="stable")[:cfg["max_targets"]]]
    targets = [NTC, *screen.labels[ranked].tolist()]
    caps = dict.fromkeys(targets, cfg["fit_target_cells_per_block"])
    caps[NTC] = cfg["fit_ntc_cells_per_block"]
    return screen.sample(blocks, targets, caps, rng, True), int(len(idx))


def panel_streams(groups, panels, rng):
    groups = {name: rng.permutation(rows) for name, rows in groups.items()}
    return {panel: {name: rows[i::len(panels)] for name, rows in groups.items()}
            for i, panel in enumerate(panels)}


def pilot_ready(screen, rows, cfg):
    return (len(rows) >= cfg["minimum_pilot_cells_per_arm"] and
            len(np.unique(screen.block_ids[rows])) >= cfg["minimum_pilot_blocks_per_arm"])


def prepare_scenario(screen, entries, pilot, fit_scores, fit_diag, fit_rows, fit_groups,
                     fit_valid, pilot_scores, pilot_rows, lock):
    cfg = lock["replay"]
    scale, family, panels, targets, n_ntc = entries
    module_state = []
    tasks = []
    used = []
    attrition = Counter()
    for panel in panels:
        control = pilot[panel][NTC][:n_ntc]
        if family in ("high_NTC", "NTC_vs_NTC") and len(control) < n_ntc:
            attrition["high_NTC_quota_unavailable"] += len(targets)
            continue
        if not pilot_ready(screen, control, cfg):
            attrition["pilot_control_support"] += len(targets)
            continue
        arms = [NTC]
        pilot_arm = [control]
        for target in targets:
            treated = pilot[panel][target][:cfg["pilot_treatment"] if target != PSEUDO else n_ntc]
            if target == PSEUDO and len(treated) < n_ntc:
                attrition["pseudo_treatment_quota_unavailable"] += 1
                continue
            if not pilot_ready(screen, treated, cfg):
                attrition["pilot_treatment_support"] += 1
                continue
            arms.append(target)
            pilot_arm.append(treated)
        if len(arms) == 1:
            continue
        scores = pilot_scores[scale][panel]
        counts = np.array([len(rows) for rows in pilot_arm])
        means = np.array([scores[np.searchsorted(pilot_rows, rows)].mean() for rows in pilot_arm])
        cov, diag = [], []
        for arm in arms:
            fit_arm = NTC if arm == PSEUDO else arm
            ii = np.searchsorted(fit_rows, fit_groups[fit_arm])
            ii = ii[fit_valid[ii]]
            cov.append(np.var(fit_scores[scale][panel][ii], ddof=1))
            diag.append(np.var(fit_diag[scale][panel][ii], axis=0, ddof=1).sum())
        contrasts = means[1:] - means[0]
        tau = max(float(np.quantile(np.abs(contrasts), cfg["effect_quantile_in_I"])),
                  np.sqrt(cfg["variance_floor"]))
        module_state.append({"panel": panel, "arms": arms, "counts": counts, "means": means,
                             "cov": np.maximum(cov, cfg["variance_floor"]),
                             "diag": np.maximum(diag, cfg["variance_floor"]), "tau": tau})
        used.extend(pilot_arm)
        tasks.extend((panel, arm) for arm in arms[1:])
    if family == "Layer_B" and len(module_state) < 2:
        raise ValueError(f"{scale}: fewer than two modules qualify in I pilot, attrition={dict(attrition)}")
    return module_state, tasks, np.unique(np.concatenate(used)) if used else np.array([], dtype=int), dict(attrition)


def positive_probability(mean, variance, tau):
    root = np.sqrt(np.maximum(variance, np.finfo(float).tiny))
    return ndtr((mean - tau) / root) + ndtr((-mean - tau) / root)


def losses(probability, cfg):
    return np.array([probability * cfg["false_negative_cost"],
                     (1 - probability) * cfg["false_positive_cost"],
                     np.broadcast_to(cfg["defer_cost"], np.shape(probability))])


def estimate(means, counts, variances):
    return means[1:] - means[0], variances[1:] / counts[1:] + variances[0] / counts[0]


def calibrate(modules, cfg, family):
    if family != "Layer_B":
        scales = [1.0]
    else:
        scales = cfg["calibration_scales"]
    lo, hi = cfg["initial_defer_band"]
    candidates = []
    for scale in scales:
        actions = []
        for module in modules:
            mean, var = estimate(module["means"], module["counts"], module["cov"])
            prob = positive_probability(mean, var * scale**2, module["tau"])
            actions.extend(np.argmin(losses(prob, cfg), axis=0))
        rate = float(np.mean(np.asarray(actions) == 2)) if actions else None
        candidates.append((scale, rate))
    if not modules:
        return {"scale": None, "initial_defer_rate": None, "in_band": False, "candidates": []}
    scale, rate = min(candidates, key=lambda x: (not lo <= x[1] <= hi,
                                                abs(x[1] - (lo + hi) / 2),
                                                abs(np.log(x[0])), x[0]))
    return {"scale": scale, "initial_defer_rate": rate, "in_band": lo <= rate <= hi,
            "candidates": candidates}


def priority(module, counts, means, arm, packet, policy, scale, cfg, nodes, weights):
    var = module["diag"] if policy == "A4-diag" else module["cov"]
    p, current = estimate(means, counts, var)
    new_count = counts.copy()
    new_count[arm] += packet
    _, future = estimate(means, new_count, var)
    if policy != "A6":
        return float(np.sum(current - future))
    now = np.min(losses(positive_probability(p, current * scale**2, module["tau"]), cfg), axis=0)
    draws = p[:, None] + np.sqrt(np.maximum(0.0, 2 * (current - future)))[:, None] * scale * nodes
    expected = np.min(losses(positive_probability(draws, future[:, None] * scale**2,
                                                  module["tau"]), cfg), axis=0) @ weights
    return max(0.0, float(np.sum(now - expected)))


def replay(screen, modules, policies, calibration, acq_scores, acq_rows, lock):
    cfg = lock["replay"]
    scale = calibration["scale"]
    packet = cfg["packet_cells"]
    nodes, weights = np.polynomial.hermite.hermgauss(cfg["quadrature_nodes"])
    weights /= np.sqrt(np.pi)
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
        budget_grid = cfg["budget_packets"]
        for budget in budget_grid:
            while len(purchases) < budget:
                candidates = [(i, j) for i, j in order if
                              offsets[i][j] + packet <= len(modules[i]["streams"][j])]
                if not candidates:
                    break
                if policy == "Equal":
                    i, j = min(candidates, key=lambda pair: offsets[pair[0]][pair[1]])
                else:
                    i, j = max(candidates, key=lambda pair: priority(
                        modules[pair[0]], counts[pair[0]], means[pair[0]], pair[1], packet,
                        policy, scale, cfg, nodes, weights))
                module = modules[i]
                start = offsets[i][j]
                picked = module["streams"][j][start:start + packet]
                observed = acq_scores[module["panel"]][np.searchsorted(acq_rows, picked)]
                means[i][j] = (means[i][j] * counts[i][j] + observed.sum()) / (counts[i][j] + packet)
                counts[i][j] += packet
                offsets[i][j] += packet
                by_block = counts_by_block(screen, picked)
                acquisition.update(by_block)
                controls += packet if j == 0 else 0
                purchases.append({"module": module["panel"], "arm": module["arms"][j],
                                  "cells_by_block": by_block})
            predictions, actions = [], []
            final_taus = []
            for m, c, u in zip(modules, counts, means):
                p, v = estimate(u, c, m["cov"])
                prob = positive_probability(p, v * scale**2, m["tau"])
                predictions.extend(p.tolist())
                actions.extend(np.argmin(losses(prob, cfg), axis=0).tolist())
                final_taus.extend([m["tau"]] * len(p))
            snapshots.append({"policy": policy, "budget_packets": budget,
                              "spent_packets": len(purchases), "A_retained": len(purchases) * packet,
                              "A_ntc_retained": controls, "A_by_block": dict(sorted(acquisition.items())),
                              "purchases": purchases.copy(), "prediction": predictions,
                              "action": actions, "tau": final_taus})
    return snapshots


def verify(screen, blocks, programs, targets, lock, rng, secondary=False):
    cfg = lock["verification"]
    names = [NTC, *targets]
    caps = dict.fromkeys(names, cfg["treatment_cells_per_block"])
    caps[NTC] = caps[PSEUDO] = cfg["ntc_cells_per_block"]
    groups = screen.sample(blocks, names, caps, rng, True)
    rows = joined_rows(groups)
    if not len(rows):
        raise ValueError("No cells found in verification source for the frozen labels")
    if secondary:
        probe = groups[NTC][:200]
        if not len(probe):
            raise ValueError("Secondary verification source has no recognizable NTC")
        screen.count_sources(probe)
    scores, valid = score_rows(screen, rows, programs, lock)
    local_block = screen.block_ids[rows]
    nblocks = len(screen.block_names)
    arms = {}
    retained_rows = {}
    minimum = cfg["minimum_cells_per_arm_per_block"]
    for arm, group in groups.items():
        idx = np.searchsorted(rows, group)
        idx = idx[valid[idx]]
        retained_rows[arm] = rows[idx]
        lane = local_block[idx]
        n = np.bincount(lane, minlength=nblocks)
        arms[arm] = {}
        for scale, panels in scores.items():
            arms[arm][scale] = {}
            for panel, outcome in panels.items():
                total = np.bincount(lane, weights=outcome[idx], minlength=nblocks)
                arms[arm][scale][panel] = np.divide(total, n, out=np.full(nblocks, np.nan),
                                                    where=n >= minimum)[blocks]
    draws = rng.integers(len(blocks), size=(cfg["bootstrap_replicates"], len(blocks)))
    weights = np.stack([np.bincount(draw, minlength=len(blocks)) for draw in draws])
    return arms, retained_rows, weights, int(len(rows) - valid.sum())


def reference_stats(contrasts, weights):
    valid = np.isfinite(contrasts)
    data = np.nan_to_num(contrasts)
    n = weights @ valid.astype(float)
    total = weights @ data
    squared = weights @ (data**2)
    r = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 1)
    residual = np.maximum(squared - total * r, 0)
    variance = np.divide(residual, n * (n - 1), out=np.full_like(total, np.nan), where=n > 1)
    return r, variance


def risk_metrics(prediction, action, tau, r, v, cfg, verification):
    # Diffuse and skeptical zero-centred normal priors, plus the flat-prior limit.
    risks = {}
    widths = [*verification["normal_prior_widths_in_tau"], None]
    for width, name in zip(widths, ("risk", "risk_prior_2tau", "risk_flat_prior")):
        shrink = 1.0 if width is None else (width * tau)**2 / ((width * tau)**2 + v)
        q = positive_probability(shrink * r, shrink * v, tau)
        risks[name] = np.take_along_axis(losses(q, cfg), np.broadcast_to(action, q.shape)[None, ...],
                                         axis=0)[0]
    hard = (np.abs(r) >= tau).astype(float)
    hard[np.isnan(r)] = np.nan
    risks["risk_plugin"] = np.take_along_axis(losses(hard, cfg),
                                             np.broadcast_to(action, hard.shape)[None, ...], axis=0)[0]
    # Mark jointly invalid bootstrap draws for every action, including defer.
    for metric in risks.values():
        metric[np.isnan(r)] = np.nan
    return {"corrected_mse": (prediction - r)**2 - v, **risks}


def interval(bootstrap, level):
    valid = bootstrap[np.isfinite(bootstrap)]
    if not len(valid):
        return None
    tail = (1 - level) / 2
    return np.quantile(valid, [tail, 1 - tail]).tolist()


def compare(summaries, lock):
    comparison = []
    cfg = lock["verification"]
    for budget, methods in summaries.items():
        keys = list(methods)
        for i, left in enumerate(keys):
            for right in keys[i + 1:]:
                metrics = {}
                for name, (point, bs) in methods[left].items():
                    other_point, other_bs = methods[right][name]
                    delta = point - other_point
                    tol = cfg["tie_tolerance"]
                    metrics[name] = {
                        "delta": float(delta.mean()),
                        "ci95": interval(bs - other_bs, cfg["confidence"]),
                        "win": int(np.sum(delta < -tol)), "tie": int(np.sum(np.abs(delta) <= tol)),
                        "loss": int(np.sum(delta > tol))
                    }
                comparison.append({"budget_packets": budget, "left": left, "right": right,
                                   "metrics": metrics})
    return comparison


def evaluate(screen, domain, blocks, scenarios, arms, retained, weights, lock):
    minimum = lock["split"]["minimum_R_blocks"]
    verification = lock["verification"]
    output = {}
    curve = []
    for key, scenario in scenarios.items():
        scale = scenario["normalization"]
        family = scenario["family"]
        tasks = scenario["tasks"]
        eligible, estimates, support = [], [], []
        attrition = Counter()
        for j, (panel, target) in enumerate(tasks):
            if panel not in arms[NTC][scale]:
                attrition["missing_frozen_program_genes"] += 1
                continue
            contrasts = arms[target][scale][panel] - arms[NTC][scale][panel]
            n = int(np.isfinite(contrasts).sum())
            if n < minimum:
                attrition["fewer_than_minimum_paired_R_blocks"] += 1
                continue
            eligible.append(j)
            estimates.append(contrasts)
            support.append(n)
        summaries = {}
        scored = []
        ref = []
        involved = {NTC, *(target for _, target in tasks)} if tasks else set()
        allocated = (np.concatenate([retained[arm] for arm in sorted(involved)])
                     if involved else np.empty(0, dtype=int))
        procurement = counts_by_block(screen, allocated)
        matched_allocation = {}
        if eligible:
            matrix = np.asarray(estimates).T
            point_r, point_v = reference_stats(matrix, np.ones(len(blocks)))
            bootstrap_r, bootstrap_v = reference_stats(matrix, weights)
            for j, task_id in enumerate(eligible):
                matched = np.flatnonzero(np.isfinite(matrix[:, j]))
                ref.append({"task_index": task_id, "r": float(point_r[j]), "v_R": float(point_v[j]),
                            "se_R": float(np.sqrt(point_v[j])), "paired_blocks": support[j],
                            "paired_lanes": screen.block_names[blocks[matched]].tolist()})
            involved = [NTC, *sorted({tasks[idx][1] for idx in eligible})]
            matched_rows = []
            for arm in involved:
                cols = [i for i, idx in enumerate(eligible) if arm == NTC or tasks[idx][1] == arm]
                used_lanes = blocks[np.isfinite(matrix[:, cols]).any(axis=1)]
                arm_rows = retained[arm]
                matched_rows.extend(arm_rows[np.isin(screen.block_ids[arm_rows], used_lanes)])
            matched_allocation = counts_by_block(screen, np.asarray(matched_rows, dtype=int))
            # Evaluate all policies on the same roster and joint control-containing draws.
            # A draw with fewer than two sampled contrasts for any retained task is omitted.
            boot_valid = np.isfinite(bootstrap_r).all(axis=1)
            for snap in scenario["snapshots"]:
                p = np.asarray(snap["prediction"])[eligible]
                action = np.asarray(snap["action"])[eligible]
                tau = np.asarray(snap["tau"])[eligible]
                point = risk_metrics(p, action, tau, point_r, point_v, lock["replay"], verification)
                boot = risk_metrics(p, action, tau, bootstrap_r[boot_valid], bootstrap_v[boot_valid],
                                    lock["replay"], verification)
                paired = {name: (value, boot[name].mean(axis=1)) for name, value in point.items()}
                summaries.setdefault(snap["budget_packets"], {})[snap["policy"]] = paired
                record = {name: {"mean": float(value.mean()),
                                 "ci95": interval(bs, verification["confidence"])}
                          for name, (value, bs) in paired.items()}
                scored.append({"policy": snap["policy"], "budget_packets": snap["budget_packets"],
                               "deferral_rate": float(np.mean(action == 2)), "metrics": record})
                ci = record["risk"]["ci95"] or [None, None]
                curve.append({"domain": domain, "normalization": scale, "family": family,
                              "policy": snap["policy"], "budget_packets": snap["budget_packets"],
                              "spent_packets": snap["spent_packets"], "A_retained": snap["A_retained"],
                              "A_ntc_retained": snap["A_ntc_retained"], "A_blocks": len(snap["A_by_block"]),
                              "n_locked_tasks": len(tasks), "n_verified_tasks": len(eligible),
                              "R_retained": sum(procurement.values()), "R_blocks": len(procurement),
                              "defer_rate": float(np.mean(action == 2)), "risk": record["risk"]["mean"],
                              "risk_ci_low": ci[0], "risk_ci_high": ci[1],
                              "risk_plugin": record["risk_plugin"]["mean"],
                              "corrected_mse": record["corrected_mse"]["mean"]})
        output[key] = {"n_locked_tasks": len(tasks), "n_verified_tasks": len(eligible),
                       "attrition": dict(attrition), "reference": ref, "R_by_block": procurement,
                       "R_matched_by_block": matched_allocation,
                       "bootstrap_complete_draws": int(boot_valid.sum()) if eligible else 0,
                       "scored": scored, "comparisons": compare(summaries, lock)}
    return output, curve


def score_rows(screen, rows, programs, lock):
    """Keep only scores and QC flags for A and R, releasing raw counts each chunk."""
    if screen.encoding == "csc_matrix" and len(rows):
        counts = screen.read(rows)
        chunks = [score(screen, counts[start:start + 2048], programs, lock)
                  for start in range(0, len(rows), 2048)]
    else:
        chunks = [score(screen, screen.read(rows[start:start + 2048]), programs, lock)
                  for start in range(0, len(rows), 2048)]
    if not chunks:
        return {scale: {key: np.empty(0) for key in programs} for scale in SCALES}, np.empty(0, dtype=bool)
    results = {scale: {panel: np.concatenate([chunk[0][scale][panel] for chunk in chunks])
                       for panel in chunks[0][0][scale]} for scale in SCALES}
    return results, np.concatenate([chunk[2] for chunk in chunks])


def retained_groups(groups, rows, mask):
    return {name: group[mask[np.searchsorted(rows, group)]] for name, group in groups.items()}


def original_target_count(screen, rows):
    return int(np.sum(~np.isin(np.unique(screen.target_ids[rows]),
                              [screen.target_index[NTC], screen.target_index[PSEUDO]])))


def primary_replay(screen, lock, seeds):
    split = split_blocks(screen, lock, next(seeds))
    screen.read_targets(split["I_fit"])
    screen.split_ntc(next(seeds))
    fit, n_candidates = fit_sample(screen, split["I_fit"], lock, next(seeds))
    if not len(fit[NTC]):
        raise ValueError("No I-fit NTC cells after deterministic pseudo-control partition")
    screen.count_sources(fit[NTC][:200])
    fit_rows = joined_rows(fit)
    raw_fit = screen.read(fit_rows)
    programs, targets = learn_programs(screen, fit, fit_rows, raw_fit, lock)
    fit_scores, fit_diag, fit_valid = score(screen, raw_fit, programs, lock, diagonal=True)
    del raw_fit
    replay_cfg = lock["replay"]
    directional = [key for key in programs if key != "Z"]
    families = {
        "Layer_B": (directional, targets, replay_cfg["pilot_ntc_scarce"]),
        "directional_scarce_NTC": (directional[:1], targets, replay_cfg["pilot_ntc_scarce"]),
        "high_NTC": (directional[:1], targets, replay_cfg["pilot_ntc_high"]),
        "zero_sum": (["Z"], targets, replay_cfg["pilot_ntc_scarce"]),
        "NTC_vs_NTC": (directional[:1], [PSEUDO], replay_cfg["pilot_ntc_high"])
    }
    pool_targets = [NTC, PSEUDO, *targets]
    caps = dict.fromkeys(pool_targets, replay_cfg["pilot_treatment"] * len(directional))
    caps[NTC] = max(replay_cfg["pilot_ntc_scarce"] * len(directional), replay_cfg["pilot_ntc_high"])
    caps[PSEUDO] = replay_cfg["pilot_ntc_high"]
    pilot = screen.sample(split["I_pilot"], pool_targets,
                          {name: 2 * cap for name, cap in caps.items()}, next(seeds), False)
    pilot_rows = joined_rows(pilot)
    pilot_scores, pilot_valid = score_rows(screen, pilot_rows, programs, lock)
    pilot = retained_groups(pilot, pilot_rows, pilot_valid)
    b_pilot = panel_streams(pilot, directional, next(seeds))
    a_pilot = panel_streams(pilot, ["single"], next(seeds))["single"]
    # The one-module ablations share pilot and acquisition order across the control regimes.
    fit_record = {"programs": programs, "targets": targets,
                  "fit_by_block": counts_by_block(screen, fit_rows[fit_valid])}
    print(f"Frozen I program fit SHA-256 {digest(fit_record)}", flush=True)
    # Freeze scenario rosters and calibrations before loading A expression.
    scenarios, states = {}, {}
    for scale in SCALES:
        for family, (panels, labels, n_ntc) in families.items():
            key = f"{scale}/{family}"
            pilot_streams = b_pilot if family == "Layer_B" else dict.fromkeys(panels, a_pilot)
            modules, tasks, used, attrition = prepare_scenario(
                screen, (scale, family, panels, labels, n_ntc), pilot_streams,
                fit_scores, fit_diag, fit_rows, fit, fit_valid,
                pilot_scores, pilot_rows, lock)
            if family in ("high_NTC", "NTC_vs_NTC"):
                scarce = states[f"{scale}/directional_scarce_NTC"]
                if not scarce and modules:
                    attrition["scarce_directional_threshold_unavailable"] = len(tasks)
                    modules, tasks, used = [], [], np.empty(0, dtype=int)
                for module in modules:
                    module["tau"] = scarce[0]["tau"]
            calibration = calibrate(modules, replay_cfg, family)
            acquisition_model = {m["panel"]: {"arms": m["arms"], "tau": m["tau"],
                                              "I_covariance_aware_variance": m["cov"].tolist(),
                                              "I_diagonal_variance": m["diag"].tolist(),
                                              "pilot_counts": m["counts"].tolist(),
                                              "pilot_means": m["means"].tolist()}
                                 for m in modules}
            scenarios[key] = {"normalization": scale, "family": family, "tasks": tasks,
                              "calibration": calibration, "I_attrition": attrition,
                              "I_acquisition_model": acquisition_model,
                              "I_pilot_by_block": counts_by_block(screen, used),
                              "I_by_block": counts_by_block(screen, np.r_[fit_rows[fit_valid], used]),
                              "I_guide_targets": original_target_count(screen, np.r_[fit_rows[fit_valid], used])}
            states[key] = modules
    calibration_hash = digest({"fit": fit_record, "scenarios": scenarios})
    print(f"Frozen I pilot calibration and task roster SHA-256 {calibration_hash}", flush=True)
    max_cells = max(replay_cfg["budget_packets"]) * replay_cfg["packet_cells"]
    a_groups = screen.sample(split["A"], pool_targets, dict.fromkeys(pool_targets, max_cells * len(directional)),
                             next(seeds), False)
    acquire_rows = joined_rows(a_groups)
    a_scores, a_valid = score_rows(screen, acquire_rows, programs, lock)
    a_groups = retained_groups(a_groups, acquire_rows, a_valid)
    b_acq = panel_streams(a_groups, directional, next(seeds))
    a_acq = panel_streams(a_groups, ["single"], next(seeds))["single"]
    for key, scenario in scenarios.items():
        modules = states[key]
        family = scenario["family"]
        for m in modules:
            assignment = b_acq[m["panel"]] if family == "Layer_B" else a_acq
            m["streams"] = [assignment[arm] for arm in m["arms"]]
        policies = replay_cfg["policies"] if family == "Layer_B" else ["A4-cov", "A4-diag", "Equal"]
        scenario["snapshots"] = replay(screen, modules, policies, scenario["calibration"],
                                        a_scores[scenario["normalization"]], acquire_rows, lock)
    frozen_hash = digest(scenarios)
    print(f"Frozen policy predictions, actions and purchases SHA-256 {frozen_hash}", flush=True)
    frozen_targets = sorted({target for sc in scenarios.values() for _, target in sc["tasks"]})
    discovery = {"fit": fit_record, "I_calibration_sha256": calibration_hash, "predictions_sha256": frozen_hash,
                 "fit_candidate_targets": n_candidates, "fit_sampled_targets": len(fit) - 1,
                 "fit_qualified_targets": len(targets),
                 "zero_depth_cells": {"I_fit": int(len(fit_rows) - fit_valid.sum()),
                                      "I_pilot": int(len(pilot_rows) - pilot_valid.sum()),
                                      "A_reservoir": int(len(acquire_rows) - a_valid.sum())}}
    return split, programs, scenarios, frozen_targets, discovery


def source_summary(screen, path):
    stat = path.stat()
    return {"path": str(path), "source_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "matrix": screen.source, "matrix_encoding": screen.encoding, "shape": list(screen.shape),
            "capture_column": screen.capture, "target_column": screen.target,
            "recognized_ntc_labels": screen.ntc_labels,
            "excluded_obs_labels_cells": int(np.sum(screen.target_ids == screen.target_index.get("", -1)))}


def run(args):
    start = time.monotonic()
    lock_bytes = args.lock.read_bytes()
    lock = json.loads(lock_bytes)
    if lock["protocol"] != "CD4-v1.8-Step3B-Step4" or lock["schema_version"] != 1:
        raise ValueError("Unrecognized protocol lock")
    primary = input_path(args.h5ad)
    secondary = input_path(args.secondary_h5ad) if args.secondary_h5ad else None
    if secondary and primary.samefile(secondary):
        raise ValueError("Secondary must be a different screen")
    seeds = iter(np.random.default_rng(seed) for seed in np.random.SeedSequence(lock["seed"]).spawn(16))
    with h5py.File(primary, "r", rdcc_nbytes=128 * 1024**2) as handle:
        screen = Screen(handle, lock)
        split, programs, scenarios, targets, discovery = primary_replay(screen, lock, seeds)
        arms, retained, boot, zero_depth = verify(screen, split["R"], programs, targets, lock, next(seeds))
        scored, curve = evaluate(screen, "primary", split["R"], scenarios, arms, retained, boot, lock)
        pools = {"I": np.r_[split["I_fit"], split["I_pilot"]], **split}
        primary_blocks = {pool: screen.block_names[lanes].tolist() for pool, lanes in pools.items()}
        domains = {"primary": {"input": source_summary(screen, primary), "blocks": primary_blocks,
                               "R_zero_depth_cells": zero_depth, "scenarios": scored}}
    if secondary:
        with h5py.File(secondary, "r", rdcc_nbytes=128 * 1024**2) as handle:
            screen = Screen(handle, lock)
            blocks = np.arange(len(screen.block_names))
            if len(blocks) < lock["split"]["minimum_R_blocks"]:
                raise ValueError("Secondary screen has fewer than six capture blocks")
            screen.read_targets(blocks)
            screen.split_ntc(next(seeds))
            arms, retained, boot, zero_depth = verify(screen, blocks, programs, targets, lock, next(seeds), True)
            scored_secondary, curve_secondary = evaluate(screen, "secondary", blocks, scenarios,
                                                         arms, retained, boot, lock)
            domains["secondary"] = {"input": source_summary(screen, secondary), "blocks": {"R": screen.block_names.tolist()},
                                     "R_zero_depth_cells": zero_depth, "scenarios": scored_secondary}
            curve.extend(curve_secondary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "step3b_budget_curve.csv"
    fields = ["domain", "normalization", "family", "policy", "budget_packets", "spent_packets",
              "A_retained", "A_ntc_retained", "A_blocks", "n_locked_tasks", "n_verified_tasks",
              "R_retained", "R_blocks", "defer_rate", "risk", "risk_ci_low", "risk_ci_high",
              "risk_plugin", "corrected_mse"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(curve)
    result = {"protocol": lock["protocol"], "schema_version": lock["schema_version"],
              "lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
              "budget_curve_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
              "seed": lock["seed"], "cost_lock": lock["cost"], "discovery": discovery,
              "action_labels": ["below_practical_magnitude", "above_practical_magnitude", "defer"],
              "scenarios": scenarios, "verification": domains,
              "elapsed_seconds": round(time.monotonic() - start, 3)}
    write_json(args.out_dir / "step3b_replogle_results.json", result)
    if not domains["primary"]["scenarios"]["SDI/Layer_B"]["n_verified_tasks"]:
        print("Primary Layer B has no tasks with joint treatment/NTC support in six R blocks", flush=True)
    print(f"Step 3B finished in {result['elapsed_seconds']:.2f}s with {len(curve)} scored policy rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--secondary-h5ad")
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("step3b_protocol_lock.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Step 3B: {exc}\n")
