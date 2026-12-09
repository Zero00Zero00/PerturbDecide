"""Render Figure 2 from the archived CF summaries."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

OUT_DIR = Path(__file__).resolve().parent
DATA = OUT_DIR / "source_data"
IA_TSV = DATA / "CF_Joint_Budget_Blind_Figure_Source.tsv"
E_JSON = DATA / "cf_E_confirmation_results.json"

LIBRARIES = {
    "GSM8151754": "IL-1β · Rep9",
    "GSM8151755": "IL-1β · Rep10",
    "GSM8151756": "Resting · Rep5",
    "GSM8151757": "Resting · Rep6",
    "GSM8151758": "TGF-β · Rep7",
}


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7.3,
        "axes.titlesize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
    })

    c_teal = "#13599D"
    c_rust = "#167064"
    c_slate = "#555d5e"
    c_light = "#e8eaea"

    with IA_TSV.open(encoding="utf-8", newline="") as f:
        ia_rows = list(csv.DictReader(f, delimiter="\t"))
    e_raw = json.loads(E_JSON.read_text(encoding="utf-8"))
    e_map = {(r["gsm"], r["program"]): r["E"] for r in e_raw["results"]}

    fig = plt.figure(figsize=(7.10, 6.40))
    gs = fig.add_gridspec(2, 2, left=.17, right=.95, top=.93, bottom=.11,
                          height_ratios=[.89,1.24], hspace=.72, wspace=.56)

    # Panel a: Three-way estimand reversal on held-out E packets (7/7 combinations)
    ax_a = fig.add_subplot(gs[0, 0])
    single_diff = [r["E"]["single"][2] for r in e_raw["results"]]  # NTC - treatment (<0 means treatment wins)
    joint_diff = [r["E"]["joint"][2] for r in e_raw["results"]]    # NTC - treatment (>0 means NTC wins)
    # Equal-variance two-target reference, calibrated from each E arm's joint baseline.
    # For w=(1,-1), Var(w' theta) = 2 V_t and one treatment packet drops it by d_t.
    # The five-target NTC percentage gives V_joint(ref) = 100 d_c / NTC_pct.
    zsum_diff = []
    for r in e_raw["results"]:
        e = r["E"]
        d_c = e["NTC_expected_shared_variance_drop"]
        d_t = e["treatment_expected_variance_drop"]
        v_t = 5 * (100 * d_c / e["joint"][1] - e["baseline_shared_variance"])
        assert e["zero_sum_shared_drop"] == 0 and v_t > 0 and d_t > 0
        zsum_diff.append(-100 * d_t / (2 * v_t))
    cats = ["Single target", "5-target mean", "Zero-sum\n(model)"]
    ax_a.axvline(0.0, color=c_slate, lw=0.9, zorder=2)
    offsets = np.linspace(-.14,.14,len(single_diff))
    for trt,ntc,y in zip(single_diff,joint_diff,offsets):
        ax_a.plot([trt,ntc],[y,1+y],color="#b3c3cb",lw=.65,zorder=1)
    for yi, (vals, col) in enumerate([(single_diff, c_teal), (joint_diff, c_rust), (zsum_diff, c_slate)]):
        jitter = np.linspace(-.14, .14, len(vals))
        ax_a.scatter(vals, np.full(len(vals), yi) + jitter, facecolors=col if yi < 2 else "none", edgecolors=col,
                     s=30, alpha=.88, zorder=4, lw=.9 if yi == 2 else 0)
        med = float(np.median(vals))
        ax_a.plot([med, med], [yi - 0.24, yi + 0.24], color="#111111", lw=1.8, zorder=5)
    ax_a.set_yticks([0, 1, 2], cats)
    ax_a.set_ylim(2.55, -0.55)
    ax_a.set_xlim(min(-12., min(zsum_diff) - 1.5), 11.5)
    ax_a.set_xlabel("NTC minus treatment drop (pp)")
    ax_a.grid(axis="x", color=c_light, lw=0.65)
    ax_a.set_axisbelow(True)
    ax_a.set_title("a   Five-cell comparisons", loc="left", pad=8, weight="bold", color="#252b2d")

    # Panel b: Crossover curves vs panel size m (exact held-out E variance drops)
    ax_b = fig.add_subplot(gs[0, 1])
    m_grid = np.arange(1, 9)
    ax_b.axhline(0.0, color=c_slate, lw=0.9, ls="--", zorder=2)
    for r in e_raw["results"]:
        e = r["E"]
        d_ntc = e["NTC_expected_shared_variance_drop"]
        d_trt = e["treatment_expected_variance_drop"]
        net = (d_ntc - d_trt / (m_grid ** 2)) * 1000.0  # variance-drop advantage x 10^3
        group = LIBRARIES[r["gsm"]].split(" · ")[0]
        color = {"IL-1β": "#13599D", "Resting": "#167064", "TGF-β": "#A84E27"}[group]
        ax_b.plot(m_grid, net, lw=1.25, marker="o", ms=2.6, color=color,
                  ls="-" if r["program"]=="ECM" else "--")
    ax_b.axvline(5,color="#a3adb3",ls=":",lw=.85,zorder=0)
    ax_b.set_xticks(m_grid)
    ax_b.set_xlabel("Equal-weight target panel size ($m$)")
    ax_b.set_ylabel(r"NTC − trt drop ($\Delta V \times 10^3$)", fontsize=8.6)
    ax_b.set_axisbelow(True)
    ax_b.legend(handles=[Line2D([],[],color=color,label=label) for label,color in
                         [("IL-1β","#13599D"),("Resting","#167064"),("TGF-β","#A84E27")]],
                loc="lower right",fontsize=6.6,frameon=False)
    ax_b.set_title("b   Crossover from held-out variance drops", loc="left", pad=8, weight="bold", color="#252b2d")

    # Panel c: Complete 10-group I/A funnel + 7-group held-out E confirmation
    ax_c = fig.add_subplot(gs[1, :])
    y = [group * 2.75 + line for group in range(5) for line in range(2)]
    highlighted = {("GSM8151756", "inflammation"), ("GSM8151757", "inflammation")}
    for yi, row in zip(y, ia_rows, strict=True):
        key = (row["library"], row["program"])
        if key in highlighted:
            ax_c.axhspan(yi - 0.42, yi + 0.42, color="#f5ede6", zorder=0)
        t_ia = float(row["treatment_median_reduction_pct"])
        n_ia = float(row["ntc_median_reduction_pct"])
        if key in e_map:
            e = e_map[key]
            t_e, n_e = e["joint"][0], e["joint"][1]
            ax_c.plot([t_ia, n_ia], [yi - 0.16, yi - 0.16], color="#c2c7c8", lw=0.9, zorder=3)
            ax_c.scatter(t_ia, yi - 0.16, facecolors="white", edgecolors=c_teal, s=18, marker="o", lw=1.0, zorder=4)
            ax_c.scatter(n_ia, yi - 0.16, facecolors="white", edgecolors=c_rust, s=22, marker="D", lw=1.0, zorder=4)
            ax_c.plot([t_e, n_e], [yi + 0.16, yi + 0.16], color="#6f787a", lw=1.25, zorder=3)
            ax_c.scatter(t_e, yi + 0.16, color=c_teal, s=22, marker="o", lw=0, zorder=5)
            ax_c.scatter(n_e, yi + 0.16, color=c_rust, s=26, marker="D", lw=0, zorder=5)
            lo, hi = e["conditional_paired_panel_interval95"]
            ax_c.text(12.2, yi, f"E: {e['joint'][2]:+.2f} [{lo:.2f}, {hi:.2f}] pp", va="center", ha="left", fontsize=7.2, color="#252b2d")
        else:
            ax_c.plot([t_ia, n_ia], [yi, yi], color="#a5a8a9", lw=1.0, zorder=3)
            ax_c.scatter(t_ia, yi, facecolors="white", edgecolors=c_teal, s=20, marker="o", lw=1.0, zorder=4)
            ax_c.scatter(n_ia, yi, facecolors="white", edgecolors=c_rust, s=24, marker="D", lw=1.0, zorder=4)
            note = "I/A: −1.82 pp (trt wins)" if key == ("GSM8151755", "ECM") else "I/A: NTC variance rose"
            ax_c.text(12.2, yi, note, va="center", ha="left", fontsize=6.7, color="#7c8789", style="italic")

    for group in range(4):
        ax_c.axhline(group * 2.75 + 1.875, color="#e4e7e7", lw=.65)
    ax_c.set_yticks(y, [f"{LIBRARIES[r['library']]}  {'ECM' if r['program']=='ECM' else 'Inf.'}" for r in ia_rows])
    ax_c.tick_params(axis="y", length=0, pad=5)
    ax_c.spines["left"].set_visible(False)
    ax_c.set_ylim(y[-1] + 0.65, -0.65)
    ax_c.set_xlim(-9.25, 25)
    ax_c.set_xticks([-8, -4, 0, 4, 8, 12])
    ax_c.axvline(0, color=c_slate, lw=0.9, zorder=2)
    ax_c.grid(axis="x", color=c_light, lw=0.65)
    ax_c.set_axisbelow(True)
    ax_c.set_xlabel("Five-target joint variance reduction (%)")
    ax_c.set_title("c   Shared initial pool | 7 selected for holdout, 3 unselected", loc="left", pad=23, weight="bold", color="#252b2d")
    ax_c.legend(handles=[
        Line2D([], [], marker="o", mfc="white", mec=c_teal, ls="", ms=4.2, label="Trt (I/A)"),
        Line2D([], [], marker="D", mfc="white", mec=c_rust, ls="", ms=4.2, label="NTC (I/A)"),
        Line2D([], [], marker="o", color=c_teal, ls="", ms=4.5, label="Trt (E)"),
        Line2D([], [], marker="D", color=c_rust, ls="", ms=4.5, label="NTC (E)"),
    ], loc="lower left", bbox_to_anchor=(-0.05, 1.005), ncol=4, frameon=False, fontsize=6.7, handletextpad=0.25, columnspacing=0.7)

    out = OUT_DIR.parent / "04_Figures" / "Figure2"
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ModuleNotFoundError:
        pass
    else:
        require_matplotlib_panel_alignment(fig, panel_ids=["a", "b", "c"], strict=True)
    plt.savefig(out.with_suffix(".pdf"))
    plt.savefig(out.with_suffix(".svg"))
    plt.savefig(out.with_suffix(".png"), dpi=600)
    plt.savefig(out.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("Saved Figure 2 to", out)


if __name__ == "__main__":
    main()
