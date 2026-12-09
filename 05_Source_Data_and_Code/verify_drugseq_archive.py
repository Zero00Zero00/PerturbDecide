"""Verify Figure 7 and Table S20 from archived whole-well data without raw counts."""
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "source_data/C2_DRUGseq"

def json_file(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))

def table(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))

def main():
    roles = table("role_manifest.tsv")
    assert len({row["well_key"] for row in roles}) == len(roles)
    roster = table("panel_manifest.tsv")
    assert len(roster) == 24 and len({row["compound"] for row in roster}) == 13
    assert sum(row["all_days_ok"] == "True" for row in table("condition_support.tsv")) == 105
    assert json_file("g1_summary.json")["role_manifest_sha256"] == hashlib.sha256((DATA/"role_manifest.tsv").read_bytes()).hexdigest()
    for day in ("w2", "w3"):
        summary = json_file(f"{day}_summary.json")
        archived = json_file(f"{day}_paths_and_actions.json")
        keys = {row["well_key"] for row in roles if row["day"] == day.upper() and row["role"] == "A"}
        for name, path in archived["paths"].items():
            assert len(path) == (0 if name == "B0" else 32)
            assert len({row["well_key"] for row in path}) == len(path)
            assert all(row["well_key"] in keys for row in path)
        digest = hashlib.sha256(json.dumps(archived["actions"], sort_keys=True).encode()).hexdigest()
        assert digest == summary["locked_actions_sha256"]
        assert archived["reference_invariance_test"]["threshold_scale_path_and_action_invariant"]
        losses = defaultdict(list)
        for row in table(f"{day}_primary_task_losses.tsv"):
            key = row["reference"], row["policy"], row["budget"]
            losses[key].append(float(row["loss"]))
        for ref, risktable in (
            ("within_primary_4tau", summary["m2_primary_risks_within"]),
            ("cross_day_9well_4tau", summary["m2_primary_risks_cross9well"]),
        ):
            for policy, values in risktable.items():
                for budget in ("0","4","8","16","32"):
                    scores = losses[(ref,policy,budget)]
                    assert len(scores) == 96 and isclose(mean(scores), values[budget], abs_tol=1e-12)
                assert isclose(mean(values[b] for b in ("4","8","16","32")), values["mean_B4_32"], abs_tol=1e-12)
        refs = defaultdict(list)
        for row in table(f"{day}_paired_precision.tsv"):
            refs[row["reference"]].append(float(row["treatment_minus_control_squared_error"]))
        for ref, label in (("within","within_day_R"), ("cross","cross_day_9well_R")):
            vals = refs[ref]
            assert len(vals) == 2400
            assert isclose(100 * mean(v > 0 for v in vals), summary["m1_estimands"][f"{label}_mean5_pct_favor_ntc"], abs_tol=1e-12)
            assert isclose(mean(vals), summary["m1_estimands"][f"{label}_mean5_se_reduction_ntc_minus_trt_mean"], abs_tol=1e-12)
        cells = table(f"{day}_fixed_path_cells.tsv")
        assert len(cells) == 18
        for row in cells:
            full = float(row["D11"])-float(row["D00"])
            assert isclose(float(row["path_comp"])+float(row["term_comp"]), full, abs_tol=1e-12)
        print(f"{day.upper()}: verified the fixed paths, paired errors and risk endpoints")


if __name__ == "__main__":
    main()

