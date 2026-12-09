"""Build Supplementary Figure S1 from the archived development and C1 summaries."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
STEM = "Supplementary_Figure_S1_V7.3"
SOURCE = HERE / "figure_source.json"
WIDTH, HEIGHT = 180, 140  # mm
INK, MUTED, GRID = "#26363D", "#4E5E65", "#DDE4E3"
TEAL, BLUE, RUST, PLUM = "#19736D", "#284B65", "#9B4828", "#6E526A"
MINT, WARM = "#E9F2F0", "#F8EEE7"
TOL = .025
PACKAGE = Path("NC_Submission_Package_v1.8_20261128")
ARCHIVE = Path("PlanA_v1.7_Blind_Recheck_20261122")
INPUTS = {
    "s1": (PACKAGE / "05_Source_Data_and_Code/source_data/Supplementary_Figure_S1_source.json",
           "4b77aa3f9ea130c1cfddc622d94eb2c253eed64a5e25f66a88eeda5766bc046c"),
    "drift": (ARCHIVE / "03_Locked_Data_and_Ledgers/CD4_v1.8_V1Review_Round2_Supplements.json",
              "40bece7a966c9bfd59c1c30f5e302a9be8456e4d16a652872b78ebffb28cd589"),
    "coverage": (ARCHIVE / "04_Archive_Checkpoints/CD4_v1.8_C1_G1_and_Formal_Progress.md",
                 "b4e0908625f288b73da8257813314497e142d3f2789019a8c7a88de93116d47b"),
    "eligibility": (ARCHIVE / "04_Archive_Checkpoints/CD4_v1.8_Blind_Execution.md",
                    "86219b5935c0f6a9accdf78b2ad8c1e109517cef24d2fa32ed9b6f048ff7adc4"),
}
# Indices in each archived anchor/sample: depth (20, 30), c (1, 0.5),
# operator (aggregate+ref, aggregate without ref, gene log+ref, gene log without ref).
DRIFT_ROWS = (
    ("Gene log, c = 0.5", (0, 1, 3), 20, .5, "gene_log", "none"),
    ("Gene log, c = 1.0", (0, 0, 3), 20, 1., "gene_log", "none"),
    ("Aggregate, no ref.", (0, 0, 1), 20, 1., "aggregate", "none"),
    ("Aggregate + ref.", (0, 0, 0), 20, 1., "aggregate", "reference"),
    ("With ref., 30 cells", (1, 0, 0), 30, 1., "aggregate", "reference"),
)
NULL_LABELS = (
    "Moderate shared · all boundary",
    "Shared-dominated · all boundary",
    "Moderate shared · mixed",
    "Unequal variances · mixed",
    "Heavy tails (t₅)",
    "Omitted common factor",
)


def require(valid, message):
    if not valid:
        raise ValueError(message)


def assemble_source(project):
    """Read approved archived derivatives and recover the exact plotted values."""
    payloads = {}
    provenance = {}
    for key, (relative, expected) in INPUTS.items():
        payload = (project / relative).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        require(digest == expected, f"Changed source {relative}: {digest}")
        payloads[key] = payload
        provenance[key] = {"path": relative.as_posix(), "sha256": digest}

    legacy = json.loads(payloads["s1"])
    archived = json.loads(payloads["drift"])["section_4_1"]
    require(archived["E_read"] is False, "Archive must predate CD4 confirmation access")
    require(legacy["members"] == 199 and legacy["gate"] == 160, "Unexpected IL2–STAT5 gate")
    require("166／160／168" in payloads["eligibility"].decode("utf-8"), "Missing eligibility receipt")
    require("372/416" in payloads["coverage"].decode("utf-8"), "Missing coverage receipt")
    m5890 = [int(p * 2) for p in legacy["M5890_pooled_percent"]]

    sample_records = archived["sample_records"]
    anchors = defaultdict(list)
    for record in sample_records.values():
        for anchor, paired_means in record["anchors"].items():
            anchors[anchor].append(paired_means)
    require((len(anchors), sum(map(len, anchors.values())),
             sum(r["cells"] for r in sample_records.values())) == (81, 253, 17016),
            "Development denominators changed")

    # The first reduction (mean of the paired draws) is already in sample_records.
    # The second gives equal weight to the eligible samples of each anchor.
    anchor_means = np.stack([np.mean(anchors[k], axis=0) for k in sorted(anchors)])
    drift = []
    for (label, idx, depth, pseudo, order, reference), legacy_row in zip(
        DRIFT_ROWS, legacy["anchor_drift"], strict=True
    ):
        values = anchor_means[(slice(None), *idx)]
        p05, median, p95 = np.quantile(values, [.05, .50, .95])
        outside = int(np.count_nonzero(np.abs(values) > TOL))
        reference_row = next(row["anchor_summary"] for row in archived["table"]
                             if (row["depth"], row["pseudocount"], row["order"], row["reference"])
                             == (depth, pseudo, order, reference))
        np.testing.assert_allclose([p05, median, p95, values.mean()],
                                   [*np.array(reference_row["quantiles"])[[0, 2, 4]],
                                    reference_row["mean"]], rtol=0, atol=1e-12)
        np.testing.assert_allclose([median, p05, p95], legacy_row[1:4], rtol=0, atol=5e-6)
        require(outside == reference_row["outside_count"] == legacy_row[4], "Tolerance count drifted")
        drift.append(dict(label=label, depth=depth, pseudocount=pseudo, operator=order,
                          reference=reference, median=float(median), p05=float(p05), p95=float(p95),
                          anchor_mean=float(values.mean()), outside=outside, anchors=values.tolist()))

    null = [dict(design=label, estimate_pct=estimate, upper_95_pct=upper)
            for label, (_, estimate, upper) in zip(NULL_LABELS, legacy["null_audit"], strict=True)]
    return {
        "source_manifest": provenance,
        "a": {"states": ["Rest", "8 h", "48 h"], "samples": ["Pooled", "D1", "D3"],
              "il2_stat5": {"members": 199, "mapped": 198, "gate_count": 160,
                           "tmm_reference": "frozen common development NTC reference",
                           "detected": legacy["detectable_IL2_STAT5"]},
              "m5890": {"members": 200, "gate_count": 160,
                        "tmm_reference": "historical within-state TMM", "pooled_detected": m5890}},
        "b": {"n_anchors": 81, "anchor_sample_pairs": 253, "development_cells": 17016,
              "paired_draws_per_anchor_sample": 24, "absolute_tolerance": TOL, "rows": drift},
        "c": {"nominal_fdr_pct": 5, "estimate_gate_pct": 6, "bound_gate_pct": 8,
              "bank_count": 6, "refits": 119994, "gaussian_outer_draws_per_design": 2000,
              "stress_outer_draws_per_design": 500, "designs": null},
        "d": {"donor": "D1", "stimulation_hours": 48, "depth_cells": 20,
              "covered": 372, "coverage_trials": 416, "coverage_gate_pct": 90},
    }


def text(fig, x, y, label, size=8, color=INK, **kwargs):
    return fig.text(x / WIDTH, y / HEIGHT, label, fontsize=size, color=color,
                    va="center", **kwargs)


def heading(fig, x, y, letter, title):
    text(fig, x, y, letter, 11.5, fontweight="bold")
    text(fig, x + 6, y, title, 10.6, fontweight="bold")


def axes(fig, x, y, w, h):
    ax = fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", length=2.4, width=.55, pad=2)
    return ax


def draw_eligibility(fig, data):
    heading(fig, 4, 133, "a", "Readout eligibility")
    text(fig, 11, 123.5, "IL2–STAT5", 9.1, BLUE, fontweight="bold")
    text(fig, 11, 118.7, "198 of 199 entries mapped", 7.5, MUTED)
    text(fig, 50.5, 123.5, "M5890", 9.1, RUST, fontweight="bold")
    text(fig, 50.5, 118.7, "Pooled", 7.5, MUTED)
    text(fig, 11, 113.3, "Detected entries (%)", 8, MUTED)
    text(fig, 50.5, 113.3, "TMM by state", 7.5, MUTED)

    a = axes(fig, 11, 81, 34.5, 28)
    m = axes(fig, 50, 81, 17.5, 28)
    x = np.arange(3)
    a.set(ylim=(75, 91), xlim=(-.47, 2.47), xticks=x, xticklabels=data["states"],
          yticks=[75, 80, 85, 90])
    m.set(ylim=(75, 91), xlim=(-.45, 2.45), xticks=x, xticklabels=data["states"], yticks=[])
    a.tick_params(axis="y", length=0)
    a.yaxis.grid(True, color=GRID, lw=.55, zorder=0)
    il2, m5890 = data["il2_stat5"], data["m5890"]
    for axis, source in ((a, il2), (m, m5890)):
        gate = 100 * source["gate_count"] / source["members"]
        axis.axhline(gate, color=MUTED, lw=.8, ls=(0, (3, 2)), zorder=2)
    # Horizontal offsets separate the three identities within each discrete state.
    for i, (offset, marker) in enumerate(((-.18, "D"), (0, "^"), (.18, "s"))):
        a.scatter(x + offset, 100 * np.array(il2["detected"])[:, i] / il2["members"],
                  s=17, marker=marker, c=TEAL, linewidths=.55, edgecolors="white", zorder=4)
    m.scatter(x, 100 * np.array(m5890["pooled_detected"]) / m5890["members"],
              s=24, marker="x", color=RUST, linewidths=1.15, zorder=4)
    m.text(.38, 77.4, "78%", fontsize=7.8, color=RUST, fontweight="bold", va="center")
    text(fig, 11, 71.4, "Gate 160/199", 7.7, MUTED)
    text(fig, 50, 71.4, "Gate 160/200", 7.7, MUTED)
    text(fig, 50, 66.5, "Rest 156/200", 7.7, RUST)
    handles = [Line2D([], [], ls="", marker=marker, color=TEAL, ms=4.5, label=name)
               for name, marker in zip(data["samples"], ("D", "^", "s"), strict=True)]
    a.legend(handles=handles, loc="center left", bbox_to_anchor=(-.02, -14.5 / 28),
             ncol=3, borderaxespad=0, frameon=False, handlelength=.8, handletextpad=.3,
             columnspacing=.8, fontsize=7.5)
    return a, m


def drift_tick(value, _):
    return "0" if value == 0 else f"{value:.2f}".replace("-", "−")


def draw_drift(fig, data):
    heading(fig, 72, 133, "b", "Aggregation before log limits drift")
    text(fig, 74, 123.5, "Per-gene log", 8.2, RUST, fontweight="bold")
    text(fig, 105, 123.5, "log₂ per gene  →  mean across genes", 8.1)
    text(fig, 74, 118.7, "Aggregate first", 8.2, TEAL, fontweight="bold")
    text(fig, 105, 118.7, "mean across genes  →  log₂ once", 8.1)
    text(fig, 74, 113.3, "20 cells, except bottom row", 7.7, MUTED)
    text(fig, 157.5, 113.3, "Outside ±0.025", 7.5, MUTED)

    b = axes(fig, 102.5, 81, 51, 28)
    counts = axes(fig, 158, 81, 17, 28)
    b.set(xlim=(-.26, .043), ylim=(4.84, -.57), yticks=[],
          xticks=[-.25, -.20, -.15, -.10, -.05, 0])
    b.xaxis.set_major_formatter(FuncFormatter(drift_tick))
    b.axvspan(-TOL, TOL, color=MINT, zorder=0)
    b.axvline(0, color=BLUE, linewidth=.8, zorder=1)
    counts.set(xlim=(0, 1.90), ylim=b.get_ylim())
    counts.set_axis_off()

    for i, row in enumerate(data["rows"]):
        color = RUST if row["operator"] == "gene_log" else TEAL
        y = i + (.25 if row["depth"] == 30 else 0)
        b.text(-.027, y, row["label"], transform=b.get_yaxis_transform(), va="center",
               ha="right", fontsize=7.8, color=color if i == 4 else INK)
        # Each vertical offset only resolves nearby marks. The x positions are unaltered.
        ordered = np.sort(row["anchors"])
        y_offsets = (np.arange(len(ordered)) * 5 % 17) / 16 * .22
        b.scatter(ordered, y + .12 + y_offsets, s=3.1, color=color, alpha=.34, lw=0, zorder=2)
        b.hlines(y - .12, row["p05"], row["p95"], color=color, lw=1.6, zorder=3)
        b.scatter(row["median"], y - .12, color=color, s=20, edgecolors="white", lw=.45, zorder=4)
        counts.barh(y, 1, height=.22, color="#E6EBEA")
        counts.barh(y, row["outside"] / data["n_anchors"], height=.22, color=color)
        counts.text(1.90, y, f'{row["outside"]}/{data["n_anchors"]}', ha="right",
                    va="center", fontsize=7.8, color=color, fontweight="bold")
    b.axhline(3.60, color=GRID, linewidth=.65)
    counts.axhline(3.60, color=GRID, linewidth=.65)

    text(fig, 128, 71.4, "Score at depth − full-depth score", 8, ha="center")
    text(fig, 102.5, 66.5, "81 anchors  ·  median and 5th–95th percentiles", 7.5, MUTED)
    return b, counts


def draw_fdr(fig, data):
    heading(fig, 4, 59.5, "c", "C1 meets its FDR gates")
    text(fig, 4, 53.4, "6 frozen null banks · 119,994 refits", 7.8, MUTED)
    text(fig, 65.5, 53.4, "Outer draws per design: Gaussian 2,000 · stress 500", 7.7, MUTED)
    c = axes(fig, 44, 15.5, 82, 29.5)
    c.set(xlim=(2.7, 8.46), ylim=(5.66, -.67), xticks=[3,4,5,6,7,8], yticks=[])
    rules = (("nominal_fdr_pct", "5% nominal", TEAL, "-."),
             ("estimate_gate_pct", "6% estimate gate", BLUE, "--"),
             ("bound_gate_pct", "8% bound gate", PLUM, ":"))
    for key, label, color, dash in rules:
        at = data[key]
        c.axvline(at, color=color, lw=.8, ls=dash, zorder=0)
        align = "right" if at == data["nominal_fdr_pct"] else "center"
        c.text(at, 1.075, label, transform=c.get_xaxis_transform(), fontsize=7.4,
               ha=align, va="center", color=color)
    c.axhline(3.52, lw=.65, color=GRID)
    for i, row in enumerate(data["designs"]):
        est, ub = row["estimate_pct"], row["upper_95_pct"]
        c.text(-.025, i, row["design"], transform=c.get_yaxis_transform(), ha="right",
               va="center", fontsize=7.8, color=MUTED if est is None else INK)
        if est is not None:
            c.hlines(i, est, ub, color=TEAL, linewidth=1.15)
            c.scatter(est, i, s=18, c=TEAL, zorder=4)
        c.scatter(ub, i, marker="|", s=55, color=BLUE, linewidths=1.2, zorder=4)
        if est is None:
            c.text(max(ub + .12, data["estimate_gate_pct"] + .12), i, f"{ub:.2f}%", va="center", fontsize=7.5, color=BLUE)
    text(fig, 85, 7, "False discovery rate (%)", 8, ha="center")
    handles = [
        Line2D([], [], ls="", marker="o", color=TEAL, ms=4, label="Estimate"),
        Line2D([], [], ls="", marker="|", color=BLUE, ms=7, label="One-sided 95% upper bound"),
    ]
    c.legend(handles=handles, loc="center left", bbox_to_anchor=(-.51, -8.5/29.5),
             borderaxespad=0, frameon=False, handlelength=.9, handletextpad=.4, fontsize=7.4)
    return c


def draw_coverage(fig, data):
    heading(fig, 133, 59.5, "d", "Coverage falls short")
    text(fig, 134, 53.4, "D1 · 48 h stimulation · 20 cells", 7.7, MUTED)
    d = axes(fig, 136, 15.5, 39, 29.5)
    gate = data["coverage_gate_pct"]
    v = 100 * data["covered"] / data["coverage_trials"]
    d.set(xlim=(88.9, 91.10), ylim=(0, 1), xticks=[89, 90, 91], yticks=[])
    d.axvline(gate, color=MUTED, lw=.85, ls=(0, (3, 2)), ymin=.10, ymax=.71)
    d.hlines(.44, v, gate, color=RUST, lw=2)
    d.scatter(v, .44, s=27, color=RUST, edgecolor="white", lw=.5, zorder=4)
    d.text(v, .59, f"{v:.2f}%", fontsize=9.4, color=RUST, ha="center", fontweight="bold")
    d.text(gate + .095, .63, "90% gate", fontsize=7.5, color=MUTED, ha="left")
    d.text(v, .18, f"{gate-v:.2f} pp short", fontsize=7.8, color=RUST, ha="center")
    text(fig, 134, 47.2, "372 of 416 draws covered", 8, BLUE)
    text(fig, 155.5, 7, "Empirical coverage (%)", 8, ha="center")
    return d


def export(data, out, audit_scripts):
    plt.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 7.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.linewidth": .65,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "s1-v7-3",
        "axes.unicode_minus": True, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    a, m = draw_eligibility(fig, data["a"])
    b, count = draw_drift(fig, data["b"])
    c = draw_fdr(fig, data["c"])
    d = draw_coverage(fig, data["d"])

    # A single light rule separates measurement development from discovery checks.
    fig.add_artist(Line2D([4/WIDTH, 175/WIDTH], [63.2/HEIGHT, 63.2/HEIGHT],
                          transform=fig.transFigure, lw=.65, color=GRID))
    if audit_scripts:
        sys.path.insert(0, str(audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig, axes=[a, m, b, count, c, d], panel_ids=["a-il2", "a-m5890", "b", "b-count", "c", "d"],
            row_groups=[["a-il2", "a-m5890"], ["a-il2", "b"], ["b", "b-count"], ["c", "d"]],
            json_out=out / f"{STEM}_alignment.json", strict=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{STEM}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{STEM}.svg", metadata={"Date": None})
    fig.savefig(out / f"{STEM}.png", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-source", type=Path, metavar="PROJECT_ROOT")
    parser.add_argument("--audit-scripts", type=Path, help="Directory with the figure QA scripts")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    if args.refresh_source:
        data = assemble_source(args.refresh_source)
        SOURCE.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        data = json.loads(SOURCE.read_text(encoding="utf-8"))
    export(data, args.out, args.audit_scripts)


if __name__ == "__main__":
    main()

