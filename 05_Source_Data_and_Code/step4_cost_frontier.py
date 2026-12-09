#!/usr/bin/env python3
"""Price realized Step 3B acquisitions and compare discrete cost–risk frontiers."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path


def stage_price(blocks, multiplier, quote, modality, cost, stage, guide_targets=0):
    loaded = [math.ceil(n * multiplier) for n in blocks.values() if n]
    capacity = modality["loaded_cells_per_unit"]
    units = [math.ceil(n / capacity) for n in loaded]
    retained = sum(blocks.values())
    price = {"retained": retained, "loaded": sum(loaded), "capture_units": sum(units)}
    if not retained:
        return dict(price, capture_usd=0, library_usd=0, setup_usd=0, sequencing_usd=0,
                    guide_usd=0, fixed_usd=0, total_usd=0)
    handling = modality["handling_usd_per_loaded_cell"][quote]
    capture_floor = modality["capture_minimum_usd_per_unit"][quote]
    components = {
        "capture_usd": sum(max(capacity * handling, capture_floor) * (u - 1)
                           + max((n - (u - 1) * capacity) * handling, capture_floor)
                           for n, u in zip(loaded, units)),
        "library_usd": (retained * modality["library_usd_per_retained_cell"][quote]
                        + sum(units) * modality["library_usd_per_unit"][quote]),
        "setup_usd": sum(units) * modality["setup_usd_per_unit"][quote],
        "sequencing_usd": max(cost["sequencing_minimum_usd_per_stage"][quote],
                              retained * modality["read_pairs_per_retained_cell"][quote]
                              * cost["sequencing_usd_per_million_pairs"][quote] / 1e6),
        "guide_usd": 0,
        "fixed_usd": modality[f"{stage}_fixed_usd"][quote],
    }
    if stage == "pilot":
        count = guide_targets if modality["guide_cost_basis"] == "per_target" else int(guide_targets > 0)
        components["guide_usd"] = count * modality["guide_build_usd"][quote]
    return dict(price, **{key: round(value, 2) for key, value in components.items()},
                total_usd=round(sum(components.values()), 2))


def priced_rows(result, curve, lock):
    cost = lock["cost"]
    snapshots = {
        key: {(s["policy"], s["budget_packets"]): s for s in scenario["snapshots"]}
        for key, scenario in result["scenarios"].items()
    }
    for row in curve:
        key = f'{row["normalization"]}/{row["family"]}'
        scenario = result["scenarios"][key]
        verification = result["verification"][row["domain"]]["scenarios"][key]
        budget = int(row["budget_packets"])
        snap = snapshots[key][row["policy"], budget]
        for name, value in (("A_retained", sum(snap["A_by_block"].values())),
                            ("R_retained", sum(verification["R_by_block"].values())),
                            ("A_blocks", len(snap["A_by_block"])),
                            ("R_blocks", len(verification["R_by_block"])),
                            ("spent_packets", snap["spent_packets"])):
            if int(row[name]) != value:
                raise ValueError(f"Replay and curve disagree on {key}/{row['policy']}/{budget}/{name}")
        metrics = {"risk", "risk_ci_low", "risk_ci_high", "risk_plugin", "corrected_mse", "defer_rate"}
        base = {}
        for field, value in row.items():
            if field in ("domain", "normalization", "family", "policy"):
                base[field] = value
            elif field in metrics:
                base[field] = float(value) if value else None
            else:
                base[field] = int(value)
        if not math.isfinite(base["risk"]):
            raise ValueError(f"Invalid risk for {key}/{row['policy']}/{budget}")
        for label, modality in cost["modalities"].items():
            for multiplier in cost["yield_multipliers"]:
                for q, quote in enumerate(cost["quotes"]):
                    stages = {
                        "I": stage_price(scenario["I_by_block"], multiplier, q, modality, cost,
                                         "pilot", scenario["I_guide_targets"] + 1),
                        "R": stage_price(verification["R_by_block"], multiplier, q, modality, cost,
                                         "verification"),
                        "A": stage_price(snap["A_by_block"], multiplier, q, modality, cost,
                                         "acquisition"),
                    }
                    overhead = round(stages["I"]["total_usd"] + stages["R"]["total_usd"], 2)
                    incremental = stages["A"]["total_usd"]
                    yield dict(base, modality=label, yield_multiplier=multiplier, quote=quote,
                               fixed_overhead_usd=overhead, incremental_A_usd=incremental,
                               total_usd=round(overhead + incremental, 2),
                               **{f"{stage}_{field}": value for stage, values in stages.items()
                                  for field, value in values.items()})


def frontier(rows):
    best_risk = math.inf
    points = []
    for row in sorted(rows, key=lambda r: (r["incremental_A_usd"], r["risk"], r["budget_packets"])):
        if row["risk"] < best_risk:
            points.append(row)
            best_risk = row["risk"]
    return points


GROUP = ("domain", "normalization", "family", "modality", "yield_multiplier", "quote")
COMPARATORS = ("A4-cov", "A4-diag")
POLICIES = ("A6", *COMPARATORS, "Equal")


def mark_frontiers(rows, tolerance):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[tuple(row[key] for key in GROUP)][row["policy"]].append(row)
    for policies in groups.values():
        for points in policies.values():
            for row in points:
                row["on_policy_frontier"] = False
                row["on_joint_frontier"] = False
            for row in frontier(points):
                row["on_policy_frontier"] = True
        combined = [row for points in policies.values() for row in points]
        joint = {(r["incremental_A_usd"], r["risk"]) for r in frontier(combined)}
        for row in combined:
            row["on_joint_frontier"] = (row["incremental_A_usd"], row["risk"]) in joint
            for comparator in COMPARATORS:
                row[f"equal_risk_savings_vs_{comparator}_usd"] = None
                row[f"equal_risk_budget_vs_{comparator}_packets"] = None
        for row in policies.get("A6", []):
            for comparator in COMPARATORS:
                matches = [r for r in policies.get(comparator, [])
                           if r["risk"] <= row["risk"] + tolerance]
                if matches:
                    best = min(matches, key=lambda r: (r["incremental_A_usd"], r["budget_packets"]))
                    row[f"equal_risk_savings_vs_{comparator}_usd"] = round(
                        best["incremental_A_usd"] - row["incremental_A_usd"], 2)
                    row[f"equal_risk_budget_vs_{comparator}_packets"] = best["budget_packets"]


def plot(rows, out, cost):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    focus = ("primary", "SDI", "Layer_B")
    modalities = list(cost["modalities"])
    fig, axes = plt.subplots(len(cost["quotes"]), len(modalities), squeeze=False,
                             figsize=(12, 9), sharey=True, constrained_layout=True)
    styles = ["-" if m == cost["default_yield_multiplier"] else "--" if m < cost["default_yield_multiplier"]
              else ":" for m in cost["yield_multipliers"]]
    colors = dict(zip(POLICIES, ("#007b76", "#245ca6", "#b04a1e", "#666666")))
    for i, quote in enumerate(cost["quotes"]):
        for j, modality in enumerate(modalities):
            ax = axes[i][j]
            ax.set_title(f"{modality} · {quote}", fontsize=10)
            ax.grid(alpha=0.22)
            if j == 0:
                ax.set_ylabel("Posterior decision risk")
            if i == len(cost["quotes"]) - 1:
                ax.set_xlabel("Incremental A cost (USD)")
            found = False
            for policy in POLICIES:
                for multiplier, style in zip(cost["yield_multipliers"], styles):
                    points = sorted((r for r in rows if r["on_policy_frontier"]
                                     and tuple(r[key] for key in GROUP[:3]) == focus
                                     and (r["modality"], r["quote"], r["policy"], r["yield_multiplier"])
                                     == (modality, quote, policy, multiplier)),
                                    key=lambda r: r["incremental_A_usd"])
                    if points:
                        found = True
                        ax.step([r["incremental_A_usd"] for r in points], [r["risk"] for r in points],
                                where="post", color=colors[policy], linestyle=style, marker=".", lw=1)
            if not found:
                ax.text(0.5, 0.5, "No verified tasks", ha="center", transform=ax.transAxes)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=color, label=policy) for policy, color in colors.items()]
    handles += [Line2D([], [], color="black", linestyle=style, label=f"{multiplier:g}× loaded")
                for multiplier, style in zip(cost["yield_multipliers"], styles)]
    fig.suptitle("Replogle cost–risk frontiers | Primary SDI Layer B")
    axes[0][-1].legend(handles=handles, fontsize=7, ncol=2)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"Figure_Step3B_Step4_Replogle_Frontier.{suffix}", dpi=200)
    plt.close(fig)


def run(args):
    lock_bytes = args.lock.read_bytes()
    curve_bytes = args.budget_csv.read_bytes()
    result_bytes = args.results_json.read_bytes()
    lock = json.loads(lock_bytes)
    result = json.loads(result_bytes)
    if lock["protocol"] != "CD4-v1.8-Step3B-Step4" or lock["schema_version"] != 1:
        raise ValueError("Unrecognized protocol lock")
    for key in ("protocol", "schema_version", "seed"):
        if result[key] != lock[key]:
            raise ValueError(f"Replay and lock disagree on {key}")
    for key, contents in (("lock_sha256", lock_bytes), ("budget_curve_sha256", curve_bytes)):
        if result[key] != hashlib.sha256(contents).hexdigest():
            raise ValueError(f"Replay does not match supplied input for {key}")
    if result["cost_lock"] != lock["cost"]:
        raise ValueError("Replay cost parameters differ from lock")
    curve = csv.DictReader(io.StringIO(curve_bytes.decode("utf-8"), newline=""))
    rows = list(priced_rows(result, curve, lock))
    mark_frontiers(rows, lock["verification"]["tie_tolerance"])
    attrition = [
        dict(domain=domain, scenario=key, n_locked_tasks=sc["n_locked_tasks"],
             n_verified_tasks=sc["n_verified_tasks"], R_attrition=sc["attrition"],
             I_attrition=result["scenarios"][key]["I_attrition"])
        for domain, verification in result["verification"].items()
        for key, sc in verification["scenarios"].items()
    ]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.out_dir / "step4_cost_frontier_table.csv"
    with table_path.open("w", encoding="utf-8", newline="") as fh:
        stage_fields = ["retained", "loaded", "capture_units", "capture_usd", "library_usd",
                        "setup_usd", "sequencing_usd", "guide_usd", "fixed_usd", "total_usd"]
        fields = [*curve.fieldnames, "modality", "yield_multiplier", "quote", "fixed_overhead_usd",
                  "incremental_A_usd", "total_usd",
                  *(f"{s}_{field}" for s in ("I", "R", "A") for field in stage_fields),
                  "on_policy_frontier", "on_joint_frontier",
                  *(f"equal_risk_{name}_vs_{p}_{unit}" for p in COMPARATORS
                    for name, unit in (("savings", "usd"), ("budget", "packets")))]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    output = {
        "protocol": lock["protocol"], "schema_version": lock["schema_version"], "seed": lock["seed"],
        "lock_sha256": result["lock_sha256"], "budget_curve_sha256": result["budget_curve_sha256"],
        "step3b_results_sha256": hashlib.sha256(result_bytes).hexdigest(),
        "table_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
        "cost_lock": lock["cost"], "risk_metric": "risk", "currency": "USD",
        "status": "priced" if any((r["domain"], r["normalization"], r["family"]) ==
                                   ("primary", "SDI", "Layer_B") for r in rows)
                  else "no_verified_primary_frontier",
        "targeted_panel_features_required": sorted({
            gene for name, entry in result["discovery"]["fit"]["programs"].items()
            if name in result["scenarios"]["SDI/Layer_B"]["I_acquisition_model"]
            for gene in entry["genes"]
        }),
        "model": {
            "capture": "Round loaded cells and capacity units per block. For each capacity unit, "
                       "charge the greater of loaded-cell handling and the capture minimum, plus library and setup.",
            "sequencing": "Reads per retained cell, with one minimum for each nonempty stage.",
            "verification": "Price all retained scenario R allocations, including unmatched blocks.",
            "secondary": "I + policy A + secondary R as replacement verification.",
            "savings": "Cheapest observed comparator at or below A6 risk minus observed A6 cost. "
                       "Null if unattainable on the grid. Negative values indicate higher A6 cost.",
        },
        "attrition": attrition, "rows": rows,
    }
    (args.out_dir / "step4_cost_frontier_results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(rows, args.out_dir, lock["cost"])
    print(f"Step 4 priced {len(rows)} policy points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-json", "--results", type=Path, required=True)
    parser.add_argument("--budget-csv", "--budget-curve", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("step3b_protocol_lock.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.exit(2, f"Step 4: {exc}\n")
