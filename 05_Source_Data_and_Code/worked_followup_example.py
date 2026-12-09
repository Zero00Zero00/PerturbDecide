"""Recreate fixed-budget choices and both locked-action confirmation bounds."""
import csv
import json
from verify_cb_derived import fixed_action_bounds, whole_well_signed_errors
from pathlib import Path

DATA = Path(__file__).resolve().parent / "source_data"


def k562_benchmarks():
    with (DATA / "Figure4_5_Mode2_budget_source.csv").open(encoding="utf-8", newline="") as f:
        rows = {(r["series"], int(r["budget"])): float(r["estimate"]) for r in csv.DictReader(f)
                if r["screen"] == "K562" and r["quantity"] == "risk"}
    b = 8
    candidate = rows[("A6-ntc-floor", b)]
    baselines = {"retain pilot": ("A6-ntc-floor", 0),
                 "equal allocation": ("Equal", b),
                 "precision with same floor": ("A4-cov-ntc-floor", b)}
    print(f"K562 at {b} packets, reference loss {candidate:.6f}")
    for label, key in baselines.items():
        print(f"  Candidate minus {label}: {candidate - rows[key]:+.6f}")


def whole_well_comparisons():
    for row in whole_well_signed_errors():
        if row["reference"] != "within":
            continue
        day = row["day"]
        count = row["n_overlapping_comparisons"]
        wins = row["dmso_wins"]
        print(f"{day}: DMSO wins {wins}/{count}; mean treatment minus DMSO {row['mean_treatment_minus_dmso']:+.6f}.")
        print(f"  Signed contributions across all comparisons: {row['negative_contribution']:+.6f}, {row['positive_contribution']:+.6f}.")
        archived = json.loads((DATA/"C2_DRUGseq"/f"{day.lower()}_summary.json").read_text(encoding="utf-8"))
        risk = archived["m2_primary_risks_within"]
        candidate = risk["A6-floor"]["mean_B4_32"]
        for baseline in ("B0", "Equal", "A4-cov-floor", "A6"):
            print(f"  A6 with floor minus {baseline}: {candidate-risk[baseline]['mean_B4_32']:+.6f}")


def print_confirmation_bounds():
    for row in fixed_action_bounds():
        unit = "rules out target" if row["unit_rules_out_target"] else "leaves target unresolved"
        print(f"{row['assay']}: unit-range bound {row['unit_range_bound']:.8f} ({unit}); "
              f"directional bound {row['directional_bound']:.8f} rules out {row['target']:.8f}. "
              f"Ceiling is {row['directional_fraction_of_target']:.2%} of the target.")


if __name__ == "__main__":
    k562_benchmarks()
    whole_well_comparisons()
    print_confirmation_bounds()
