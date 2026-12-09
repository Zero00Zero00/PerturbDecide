
"""Summarize fixed-path terminal-scale sensitivity in all archived R7 alternatives."""

from argparse import ArgumentParser
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def classify(before, after, paired):
    if float(before["estimate"]) < 0 < float(after["estimate"]):
        supported = float(before["hi"]) < 0 < float(after["lo"]) and float(paired["lo"]) > 0
        return "negative_to_positive", supported
    if float(after["estimate"]) < 0 < float(before["estimate"]):
        supported = float(after["hi"]) < 0 < float(before["lo"]) and float(paired["hi"]) < 0
        return "positive_to_negative", supported
    return "no_strict_reversal", False


def summarize(r7, output):
    ledger = read_table(r7 / "r7_scenario_ledger.csv")
    contrasts = read_table(r7 / "r7_all_contrasts.csv")
    means = {(row["screen"], row["kind"], row["seed"], row["measure"]): row
             for row in contrasts if row["budget"] == "mean"}
    rows = []
    for run in ledger:
        if run["kind"] == "original":
            continue
        key = tuple(run[k] for k in ("screen", "kind", "seed"))
        assert run["status"] == "complete", key
        summary = {name: run[name] for name in ("screen", "kind", "seed", "verified_tasks", "valid_draws")}
        for label, roster, variance in [
            *[(f"D{cell}", f"D_roster_{cell}", f"D_variance_{cell}") for cell in ("00", "01", "10", "11")],
            *[(f"terminal_at_{i}", f"terminal_at_{i}_roster", f"terminal_at_{i}_variance") for i in (0, 1)],
        ]:
            a, b = means[(*key, roster)], means[(*key, variance)]
            for field in ("estimate", "lo", "hi"):
                assert a[field] and a[field] == b[field], (key, label, field)
                summary[f"{label}_{field}"] = a[field]
        for i in (0, 1):
            before, after, paired = [means[(*key, column)] for column in
                                     (f"D_roster_{i}0", f"D_roster_{i}1", f"terminal_at_{i}_roster")]
            delta = float(after["estimate"]) - float(before["estimate"])
            assert isclose(delta, float(paired["estimate"]), rel_tol=0, abs_tol=1e-12), key
            pattern, supported = classify(before, after, paired)
            summary[f"path_{i}_reversal"] = pattern
            summary[f"path_{i}_interval_support"] = supported
        rows.append(summary)

    assert len(rows) == 42 and len({(r["screen"],r["kind"],r["seed"]) for r in rows}) == 42
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    stats = {}
    for screen in ("K562", "RPE1", "HepG2"):
        for kind, count in (("queue", 8), ("split", 6)):
            cases = [row for row in rows if (row["screen"], row["kind"]) == (screen, kind)]
            assert len(cases) == count
            group = {"n": count}
            for i in (0, 1):
                delta = [float(row[f"terminal_at_{i}_estimate"]) for row in cases]
                group[str(i)] = {
                    "median_min_max": [median(delta), min(delta), max(delta)],
                    "switches": dict(Counter(row[f"path_{i}_reversal"] for row in cases)),
                    "supported": dict(Counter(row[f"path_{i}_reversal"] for row in cases
                                              if row[f"path_{i}_interval_support"])),
                }
            stats[f"{screen}_{kind}"] = group
    return stats


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--r7-dir", type=Path, default=ROOT / "source_data" / "R7")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.r7_dir, args.output), indent=2))

