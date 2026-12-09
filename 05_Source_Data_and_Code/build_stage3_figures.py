#!/usr/bin/env python3
"""Generate publication-grade Figure 2 (Known-truth N=20,000 + A5) and Figure 5 (Joint K562 + Step 10.5 Transport)."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
    })


def build_figure2_known_truth():
    j2 = json.loads((ROOT / "two_layer_identification" / "two_layer_identification_results.json").read_text(encoding="utf-8"))["results"]
    j5_raw = json.loads((ROOT / "two_layer_identification" / "step5_alignment_results.json").read_text(encoding="utf-8"))
    j5 = j5_raw["results"]
    settings_order = ["central", "epsilon_0.20", "epsilon_0.30", "h_0.10", "h_0.20", "defer_0.15", "defer_0.35"]
    setting_labels = {
        "central": "Central (0.25, 0.15, 0.25)",
        "epsilon_0.20": "Margin ε = 0.20",
        "epsilon_0.30": "Margin ε = 0.30",
        "h_0.10": "Smoothing h = 0.10",
        "h_0.20": "Smoothing h = 0.20",
        "defer_0.15": "Defer cost c_U = 0.15",
        "defer_0.35": "Defer cost c_U = 0.35",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), gridspec_kw={"width_ratios": [1.0, 1.15, 1.35]}, constrained_layout=True)

    # Panel a: Layer A (A4-cov vs A4-diag) % relative change in MSE and Decision Loss
    ax = axes[0]
    a_cases = [("A1", "known"), ("A1", "plug_in"), ("A2", "known"), ("A2", "plug_in"), ("A3", "known"), ("A3", "plug_in")]
    a_labels = ["A1 known\n(low NTC)", "A1 plug-in\n(low NTC)", "A2 known\n(high NTC)", "A2 plug-in\n(high NTC)", "A3 known\n(zero-sum)", "A3 plug-in\n(zero-sum)"]
    y = np.arange(len(a_cases))
    mse_pct = [-100.0 * j2[d][m]["paired_mse_candidate_minus_baseline"]["relative_reduction"] for d, m in a_cases]
    loss_pct = [-100.0 * j2[d][m]["paired_loss_candidate_minus_baseline"]["relative_reduction"] for d, m in a_cases]
    h_bar = 0.35
    ax.axvline(0, color="#666666", lw=0.8)
    ax.barh(y - h_bar / 2, mse_pct, height=h_bar, color="#245ca6", label="MSE change (%)")
    ax.barh(y + h_bar / 2, loss_pct, height=h_bar, color="#007b76", label="Decision loss change (%)")
    for idx, (mv, lv) in enumerate(zip(mse_pct, loss_pct)):
        if abs(mv) > 0.05:
            ax.text(mv - 0.35, idx - h_bar / 2, f"{mv:+.2f}%", va="center", ha="right", fontsize=6.8, color="#1a3e72")
        if abs(lv) > 0.05:
            ax.text(lv - 0.35, idx + h_bar / 2, f"{lv:+.2f}%", va="center", ha="right", fontsize=6.8, color="#005551")
    ax.set_yticks(y, a_labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-19.5, 2.5)
    ax.set_xlabel("Relative change: A4-cov vs A4-diag (%)")
    ax.set_title("a  Layer A: shared-control covariance ID", loc="left", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.2, frameon=False)
    ax.grid(axis="x", alpha=0.22)

    # Panel b: Layer B (A6 vs A4-cov): MSE rises while Decision Loss drops!
    ax = axes[1]
    b_cases = [("B1", "known"), ("B1", "plug_in"), ("B2", "known"), ("B2", "plug_in"), ("B3", "known"), ("B3", "plug_in")]
    b_labels = ["B1 known\n(2-mod)", "B1 plug-in\n(2-mod)", "B2 known\n(2-mod)", "B2 plug-in\n(2-mod)", "B3 known\n(1-mod ctrl)", "B3 plug-in\n(1-mod ctrl)"]
    yb = np.arange(len(b_cases))
    b_mse = [-100.0 * j2[d][m]["paired_mse_candidate_minus_baseline"]["relative_reduction"] for d, m in b_cases]
    b_loss = [-100.0 * j2[d][m]["paired_loss_candidate_minus_baseline"]["relative_reduction"] for d, m in b_cases]
    ax.axvline(0, color="#666666", lw=0.8)
    ax.barh(yb - h_bar / 2, b_mse, height=h_bar, color="#b04a1e", label="MSE change (%)")
    ax.barh(yb + h_bar / 2, b_loss, height=h_bar, color="#007b76", label="Decision loss change (%)")
    for idx, (mv, lv) in enumerate(zip(b_mse, b_loss)):
        if abs(mv) > 0.01:
            ha = "left" if mv > 0 else "right"
            off = 0.08 if mv > 0 else -0.08
            ax.text(mv + off, idx - h_bar / 2, f"{mv:+.2f}%", va="center", ha=ha, fontsize=6.8, color="#823412")
        if abs(lv) > 0.01:
            ax.text(lv - 0.08, idx + h_bar / 2, f"{lv:+.2f}%", va="center", ha="right", fontsize=6.8, color="#005551")
    ax.set_yticks(yb, b_labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-2.95, 2.95)
    ax.set_xlabel("Relative change: A6 vs A4-cov (%)")
    ax.set_title("b  Layer B: precision diverges from decision", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.2, frameon=False)
    ax.grid(axis="x", alpha=0.22)

    # Panel c: A6 minus A5 Wald power baseline across all 28 two-module comparisons (N=20,000 each)
    ax = axes[2]
    ax.axvline(0, color="#666666", lw=0.85, ls="--")
    combos = [("B1", "known", "#007b76", "o", "B1 known"),
              ("B1", "plug_in", "#245ca6", "s", "B1 plug-in"),
              ("B2", "known", "#d95f02", "^", "B2 known"),
              ("B2", "plug_in", "#e7298a", "D", "B2 plug-in")]
    offsets = [-0.21, -0.07, 0.07, 0.21]
    ys = np.arange(len(settings_order))
    for (design, mode, col, mk, lbl), off in zip(combos, offsets):
        deltas = [1000.0 * j5[design][s][mode]["paired_loss"]["A6_minus_A5"]["mean"] for s in settings_order]
        lo = [1000.0 * (j5[design][s][mode]["paired_loss"]["A6_minus_A5"]["mean"] - j5[design][s][mode]["paired_loss"]["A6_minus_A5"]["ci95"][0]) for s in settings_order]
        hi = [1000.0 * (j5[design][s][mode]["paired_loss"]["A6_minus_A5"]["ci95"][1] - j5[design][s][mode]["paired_loss"]["A6_minus_A5"]["mean"]) for s in settings_order]
        ax.errorbar(deltas, ys + off, xerr=[lo, hi], fmt=mk, color=col, ms=3.8, lw=1.1, capsize=2, label=lbl)
    ax.set_yticks(ys, [setting_labels[s] for s in settings_order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-5.8, 2.0)
    ax.set_xlabel(r"Paired loss: A6 minus A5 Wald power ($\times 10^{-3}$, $\pm 95\%$ MC CI)")
    ax.set_title("c  A6 beats Wald power A5 in 27/28 settings", loc="left", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.22)

    fig.suptitle("Matched Known-Truth Two-Layer Identifiability Benchmark (N = 20,000 Replicates per Setting)", fontsize=10.5, fontweight="bold")
    out_dir = ROOT / "Figure2_KnownTruth_v1.8"
    out_dir.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"Figure2_KnownTruth_N20000.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


def build_figure5_transport():
    k562_curve = list(csv.DictReader((ROOT / "step3b_replogle_and_cost" / "results_k562_step10_phase1_20261128" / "step10_phase1_budget_curve.csv").open(encoding="utf-8")))
    k562_drift = list(csv.DictReader((ROOT / "step3b_replogle_and_cost" / "results_k562_step10_phase1_20261128" / "step10_low_depth_drift.csv").open(encoding="utf-8")))
    rpe1_sum = list(csv.DictReader((ROOT / "step3b_replogle_and_cost" / "results_step10_5_rpe1_20261128" / "step10_5_rpe1_summary_B4_to_32.csv").open(encoding="utf-8")))
    hepg2_sum = list(csv.DictReader((ROOT / "step3b_replogle_and_cost" / "results_step10_5_hepg2_20261128" / "step10_5_hepg2_summary_B4_to_32.csv").open(encoding="utf-8")))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), gridspec_kw={"width_ratios": [1.1, 1.25, 1.0]}, constrained_layout=True)

    # Panel a: K562 Mode 2 whole_transcriptome_joint risk trajectories (I-calibrated log-module score)
    ax = axes[0]
    styles = [
        ("A4-cov", "#245ca6", "-o", "A4-cov"),
        ("A4-cov-ntc-floor", "#5d90c8", "--s", "A4-cov-ntc-floor"),
        ("A6", "#007b76", "-^", "A6 (unguarded)"),
        ("A6-ntc-floor", "#d95f02", "-D", "A6-ntc-floor"),
        ("A6-eb", "#7570b3", ":v", "A6-eb"),
        ("Equal", "#777777", ":.", "Equal"),
    ]
    for pol, col, fmt, lbl in styles:
        pts = sorted((r for r in k562_curve if r["domain"] == "whole_transcriptome_joint" and r["normalization"] == "SDI" and r["policy"] == pol),
                     key=lambda r: int(r["budget_packets"]))
        ax.plot([int(r["budget_packets"]) for r in pts], [float(r["risk"]) for r in pts], fmt, color=col, lw=1.6, ms=4.5, label=lbl)
    ax.set_xticks([0, 4, 8, 16, 32])
    ax.set_xlabel("Physical acquisition budget (8-cell packets)")
    ax.set_ylabel("Held-out posterior decision risk")
    ax.set_title("a  K562 whole-transcriptome joint update", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.0, frameon=False)
    ax.grid(alpha=0.22)

    # Panel b: Step 10.5 Frozen Algorithm Transport (RPE1 & HepG2 Mode 2 mean_risk_B4_to_32 contrasts)
    ax = axes[1]
    ax.axvline(0, color="#666666", lw=0.85, ls="--")
    contrasts = [
        ("A6-ntc-floor - A4-cov", "H1a: A6-ntc-floor − A4-cov"),
        ("A6-ntc-floor - A4-cov-ntc-floor", "H1b: A6-ntc-floor − A4-cov-ntc-floor"),
        ("A6-ntc-floor - A6", "H2: A6-ntc-floor − A6"),
        ("A6-eb-floor - A4-cov-ntc-floor", "Secondary: A6-eb-floor − A4-cov-ntc-floor"),
        ("A4-cov-ntc-floor - A4-cov", "Secondary: A4-cov-ntc-floor − A4-cov"),
    ]
    rpe1_map = {r["contrast"]: r for r in rpe1_sum if r["mode"] == "whole_transcriptome_joint" and r["normalization"] == "SDI"}
    hepg2_map = {r["contrast"]: r for r in hepg2_sum if r["mode"] == "whole_transcriptome_joint" and r["normalization"] == "SDI"}
    yc = np.arange(len(contrasts))
    for idx, (key, _) in enumerate(contrasts):
        for off, mp, col, mk, lbl in ((-0.15, rpe1_map, "#245ca6", "o", "RPE1 (primary, 96/96)"),
                                      (+0.15, hepg2_map, "#d95f02", "s", "HepG2 (cross-study, 92/92)")):
            row = mp[key]
            d = float(row["delta_mean_risk_B4_to_32"])
            lo = d - float(row["ci95_low"])
            hi = float(row["ci95_high"]) - d
            ax.errorbar(d, idx + off, xerr=[[lo], [hi]], fmt=mk, color=col, ms=4.8, lw=1.4, capsize=2.5,
                        label=lbl if idx == 0 else None)
    ax.set_yticks(yc, [lbl for _, lbl in contrasts], fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlim(-0.028, 0.026)
    ax.set_xlabel("Δ mean risk across B=4..32 (negative favors left)")
    ax.set_title("b  Step 10.5 frozen algorithm transport", loc="left", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.2, frameon=False)
    ax.grid(axis="x", alpha=0.22)

    # Panel c: Step 10.2 K562 I-calibrated log-module score vs log1p_CPM low-depth attenuation slopes
    ax = axes[2]
    fracs = [0.5, 0.25, 0.125]
    x_pos = np.arange(len(fracs))
    for s_key, col, mk, lbl in (("SDI", "#007b76", "o", "I-cal. log-module score"),
                                ("log1p_CPM", "#b04a1e", "s", "log1p CPM")):
        vals = []
        for f in fracs:
            slopes = [float(r["attenuation_slope"]) for r in k562_drift if r["internal_scale"] == s_key and float(r["thinning_fraction"]) == f]
            vals.append(slopes)
        means = [np.mean(v) for v in vals]
        mins = [np.min(v) for v in vals]
        maxs = [np.max(v) for v in vals]
        ax.plot(x_pos, means, marker=mk, color=col, lw=1.8, ms=5, label=lbl)
        ax.fill_between(x_pos, mins, maxs, color=col, alpha=0.16)
    ax.axhline(1.0, color="#666666", lw=0.8, ls=":")
    ax.set_xticks(x_pos, ["0.50×\n(6,081 UMI)", "0.25×\n(3,037 UMI)", "0.125×\n(1,513 UMI)"], fontsize=7.5)
    ax.set_ylim(0.45, 1.12)
    ax.set_ylabel("Contrast attenuation slope (M1–M4 mean & range)")
    ax.set_title("c  K562 score shows low-depth attenuation", loc="left", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.2, frameon=False)
    ax.grid(alpha=0.22)

    fig.suptitle("Joint Whole-Transcriptome Replay, External Algorithm Transport, and Low-Depth Scoring Scope", fontsize=10.5, fontweight="bold")
    out_dir = ROOT / "Figure5_Transport_v1.8"
    out_dir.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"Figure5_Transport_and_Joint.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


if __name__ == "__main__":
    setup_style()
    build_figure2_known_truth()
    build_figure5_transport()
    print("Generated Figure2_KnownTruth_N20000 and Figure5_Transport_and_Joint cleanly.")
