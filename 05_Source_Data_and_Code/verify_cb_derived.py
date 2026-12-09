"""Verify published-data summaries without opening confirmation scores."""
import argparse
import csv
import json
from collections import Counter
from math import erf, isclose, sqrt
from pathlib import Path

DATA = Path(__file__).resolve().parent / "source_data"


def read_json(rel):
    return json.loads((DATA / rel).read_text(encoding="utf-8"))


def tsv(rel):
    with (DATA / rel).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def fixed_action_bounds():
    cd4 = read_json("Figure6_CD4_stopping.json")
    ha1e = read_json("LINCS_HA1E/actions_lock.json")
    protocol = read_json("LINCS_HA1E/protocol_lock.json")
    published = {r["screen"]:r for r in tsv("Main_Figures/Fig08_V5.3_bounds.tsv")}
    cases = cd4["cases"]
    assert all(r["A4"]["action"] == "defer" and r["A6"]["action"] == "equivalent" for r in cases)
    assert len(cases) == 3 and cd4["n_tasks"] == 800
    # Fixed working parameters from the published CD4 loss specification.
    margin, smoothing, defer_cost = 0.25, 0.15, 0.25
    cd4_max = erf(margin / (sqrt(2) * smoothing)) - (1 - defer_cost)
    a4, a6 = ha1e["actions"]["A4"], ha1e["actions"]["A6"]
    changes = [(u, v) for u, v in zip(a4, a6) if u != v]
    assert len(a4) == len(a6) == 68 and changes == [("defer", "within")]
    assert protocol["loss"] == {"within": "q", "outside": "1-q", "defer": 0.25}
    assert ha1e["reference_values_read"] is False and ha1e["reference_gate"] is False
    entries = [
        ("CD4", cd4["n_tasks"], len(cases), cd4_max, cd4["anchor"], cd4["bound"]),
        ("HA1E", len(a4), len(changes), protocol["loss"]["defer"],
         protocol["minimum_gain"], ha1e["bound"]["gain_upper"]),
    ]
    results = []
    for label, n, disagreements, max_delta, target, archived in entries:
        unit_bound = disagreements / n
        direction_bound = unit_bound * max_delta
        assert isclose(direction_bound, archived, rel_tol=0, abs_tol=1e-13)
        row = dict(assay=label, n_fixed_tasks=n, n_disagreements=disagreements,
                   unit_range_bound=unit_bound, directional_bound=direction_bound,
                   target=target, directional_fraction_of_target=direction_bound/target,
                   unit_rules_out_target=unit_bound<target,
                   directional_rules_out_target=direction_bound<target)
        assert row["directional_rules_out_target"]
        assert row["unit_rules_out_target"] == (label == "CD4")
        anchor = published[{"CD4":"Primary CD4","HA1E":"LINCS HA1E"}[label]]
        assert int(anchor["discordance"]) == disagreements and int(anchor["n"]) == n
        assert isclose(float(anchor["upper"]), direction_bound, rel_tol=0, abs_tol=1e-13)
        assert float(anchor["target"]) == target
        results.append(row)
    return results


def whole_well_signed_errors():
    figure = {(r["day"], r["reference"]): r for r in tsv("Main_Figures/Fig07_V5.3_error_summary.tsv")}
    contributions = {(r["day"],r["reference"]): r for r in
                     tsv("Main_Figures/Fig07_V5.3_signed_error_contributions.tsv")}
    out = []
    for day in ("W2", "W3"):
        rows = tsv(f"C2_DRUGseq/{day.lower()}_paired_precision.tsv")
        groups = Counter(r["reference"] for r in rows)
        assert groups == {"within": 2400, "cross": 2400}, groups
        for name in ("within", "cross"):
            subset = [r for r in rows if r["reference"] == name]
            key = lambda r: (r["plate"], r["module"], r["panel_id"])
            assert len({key(r) for r in subset}) == 2400
            total = len(subset)
            gaps, d_changes, t_changes = [], [], []
            for r in subset:
                assert r["day"] == day
                assert len(set(r["conditions"].split("|"))) == 5
                assert len(set(r["alternative_treatment_wells"].split("|"))) == 5
                pilot = float(r["pilot_squared_error"])
                control = float(r["control_squared_error"])
                treatment = float(r["treatment_squared_error_mean"])
                ref = float(r["reference_panel_mean"])
                assert isclose(pilot, (float(r["pilot_panel_mean"]) - ref)**2, rel_tol=0, abs_tol=1e-14)
                assert isclose(control, (float(r["control_updated_panel_mean"]) - ref)**2, rel_tol=0, abs_tol=1e-14)
                gap = treatment - control
                assert isclose(gap, float(r["treatment_minus_control_squared_error"]), rel_tol=0, abs_tol=1e-14)
                gaps.append(gap)
                d_changes.append(control - pilot)
                t_changes.append(treatment - pilot)
            mean_d = sum(d_changes)/total
            mean_t = sum(t_changes)/total
            negative = sum(min(v,0) for v in gaps)/total
            positive = sum(max(v,0) for v in gaps)/total
            mean_gap = sum(gaps)/total
            assert isclose(mean_gap, negative+positive, rel_tol=0, abs_tol=1e-14)
            assert isclose(mean_gap, mean_t-mean_d, rel_tol=0, abs_tol=1e-14)
            wins = sum(v>0 for v in gaps)
            ties = sum(v==0 for v in gaps)
            losses = sum(v<0 for v in gaps)
            anchor = figure[(day,name)]
            parts = contributions[(day,name)]
            assert (int(anchor["pairs"]), int(anchor["wins"]), int(parts["ties"]), int(parts["losses"])) == (total,wins,ties,losses)
            for raw, scaled in ((mean_gap, anchor["mean_diff"]), (mean_d, anchor["control_pilot"]),
                                (mean_t, anchor["treatment_pilot"]), (negative, parts["mean_negative"]),
                                (positive, parts["mean_positive"])):
                assert isclose(raw, float(scaled)/1000, rel_tol=0, abs_tol=1e-14)
            out.append(dict(day=day, reference=name, n_overlapping_comparisons=total, dmso_wins=wins,
                            ties=ties, dmso_losses=losses, negative_contribution=negative,
                            positive_contribution=positive, mean_treatment_minus_dmso=mean_gap,
                            dmso_minus_pilot_mse=mean_d, treatment_minus_pilot_mse=mean_t))
            if (day,name) == ("W3","within"):
                assert (wins,ties,losses) == (1485,0,915)
                assert [round(v*1000,3) for v in (negative,positive,mean_gap,mean_d,mean_t)] == [-1.146,.927,-.219,.172,-.047]
    return out


def tact_reporting():
    from statistics import mean, stdev
    from scipy.stats import t
    summary = read_json("Supplementary_Figure_S3_Tact_summary.json")
    rows = []
    for observed in summary["rows"]:
        values = [-value for value in observed["donors"].values()]
        dof = len(values)-1
        delta = mean(values)-summary["threshold_b"]
        se = stdev(values)/sqrt(len(values))
        statistic = delta/se
        confidence = t.ppf(.95, dof)*se
        for direction, p in (("above", t.sf(statistic, dof)), ("below", t.cdf(statistic,dof))):
            rows.append(dict(target=observed["target"], direction=direction, n=len(values), df=dof,
                             alpha=summary["holm_alpha"], mean_b=mean(values), contrast_to_threshold=delta,
                             contrast_ci90_lower=delta-confidence, contrast_ci90_upper=delta+confidence,
                             t_statistic=statistic, raw_one_sided_p=float(p), locked_Holm_p=observed[f"Holm_{direction}"]))
    assert len(rows) == summary["holm_family"] == 18
    hold = 0
    for rank, row in enumerate(sorted(rows, key=lambda r:r["raw_one_sided_p"])):
        hold = min(1, max(hold, row["raw_one_sided_p"]*(len(rows)-rank)))
        assert isclose(hold, row["locked_Holm_p"], rel_tol=0, abs_tol=1e-10), row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional output directory for regenerated TSVs")
    args = parser.parse_args()
    for filename, rows in [("fixed_action_bound_comparison.tsv", fixed_action_bounds()),
                           ("whole_well_signed_errors.tsv", whole_well_signed_errors()),
                           ("tact_test_reporting.tsv", tact_reporting())]:
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            with (args.output / filename).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
        print(filename, rows if len(rows) < 10 else f"{len(rows)} tests and Holm-adjusted options verified")


if __name__ == "__main__":
    main()


