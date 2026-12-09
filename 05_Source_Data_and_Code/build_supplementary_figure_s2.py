"""Render Supplementary Figure S2 from archived Mode 1 plot data."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "source_data"
FIGURES = HERE.parent / "04_Figures"
BUDGETS = (0, 4, 8, 16, 32)
MODALITIES = ("Arrayed well-based", "Targeted sub-pool", "Pooled Perturb-seq")
POLICIES = {
    "A6": ("#176B63", "o", True),
    "A4-cov": ("#3B6594", "s", True),
    "A4-diag": ("#85602D", "D", False),
    "Equal": ("#72767B", "x", False),
}
INK = "#26313B"
GRID = "#E4E8EB"
SCALE_STYLES = {"SDI": ("#176B63", "o", -0.09), "log1p_CPM": ("#79528E", "s", 0.09)}


def read_data():
    with (RESULTS / "Figure6a_paired_risk.csv").open(newline="", encoding="utf-8") as handle:
        paired = list(csv.DictReader(handle))
    with (RESULTS / "Figure6b_d_cost_points.csv").open(newline="", encoding="utf-8") as handle:
        points = list(csv.DictReader(handle))
    for row in paired:
        row["budget_packets"] = int(row["budget_packets"])
        for key in ("risk_delta", "ci_low", "ci_high"):
            row[key] = float(row[key])
    for row in points:
        row["budget_packets"] = int(row["budget_packets"])
        row["on_joint_frontier"] = row["on_joint_frontier"].lower() in {"true", "1"}
        for key in ("risk", "incremental_A_usd"):
            row[key] = float(row[key])
    return paired, points


def style_axis(ax, letter, title):
    ax.set_label(letter)
    ax.text(-0.15, 1.10, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=10, ha="left", va="center")
    ax.set_title(title, loc="left", pad=10, fontweight="bold")
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)


def plot_paired(ax, rows):
    style_axis(ax, "a", "Paired decision risk")
    ax.axhline(0, color="#70777C", lw=0.8)
    for scale, (color, marker, offset) in SCALE_STYLES.items():
        values = [r for r in rows if r["scale"] == scale]
        x = [i + offset for i in range(len(values))]
        y = [r["risk_delta"] for r in values]
        label = "I-calibrated log-module" if scale == "SDI" else "log1p CPM"
        ax.plot(x, y, color=color, marker=marker, label=label, linewidth=1.1,
                markersize=4, markerfacecolor=color if scale == "SDI" else "white")
        ax.vlines(x, [r["ci_low"] for r in values], [r["ci_high"] for r in values],
                  color=color, linewidth=1.0, zorder=2.5)
    ax.set(xticks=range(5), xticklabels=BUDGETS, xlim=(-0.42, 4.42), ylim=(-0.040, 0.056),
           xlabel="Acquisition budget (packets)", ylabel="Risk difference (A6 minus A4-cov)")
    ax.legend(loc="upper left", frameon=False, ncols=2, handlelength=1.4, columnspacing=0.9)


def plot_cost(ax, letter, modality, rows):
    style_axis(ax, letter, modality)
    points = [r for r in rows if r["modality"] == modality]
    cost = "incremental_A_usd"
    coords = sorted({(r[cost] / 1000, r["risk"]) for r in points if r["on_joint_frontier"]})
    assert all(left[0] < right[0] and left[1] > right[1] for left, right in zip(coords, coords[1:]))
    maximum = max(r[cost] for r in points) / 1000
    intercept, risk = map(list, zip(*coords))
    ax.step(intercept + [maximum * 1.02], risk + [risk[-1]], where="post",
            color="#969FA5", lw=1.1, zorder=2)
    for policy in ("Equal", "A4-cov", "A6", "A4-diag"):
        color, marker, filled = POLICIES[policy]
        series = [p for p in points if p["policy"] == policy]
        ax.plot([r[cost] / 1000 for r in series], [r["risk"] for r in series],
                ls="none", marker=marker, color=color, markeredgewidth=0.9,
                markerfacecolor=color if filled else "none", markersize=4.3 if filled else 5.0)
    four = next(p for p in points if p["policy"] == "A6" and p["budget_packets"] == 4)
    ax.annotate("4 packets", (four[cost] / 1000, four["risk"]), xytext=(-4, -8),
                textcoords="offset points", color=POLICIES["A6"][0], fontsize=6.8, ha="right", va="top")
    ax.set(xlim=(-maximum * 0.065, maximum * 1.09), ylim=(0.136, 0.271),
           yticks=(0.15, 0.20, 0.25), xlabel="Modeled acquisition cost (USD thousands)",
           ylabel="I-calibrated score risk")
    ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-scripts", type=Path, help="Directory containing audit_panel_alignment.py")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9.5, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
        "axes.labelcolor": INK, "axes.edgecolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })
    paired, points = read_data()
    fig, axs = plt.subplots(2, 2, figsize=(7.09, 5.71))
    fig.subplots_adjust(left=0.115, right=0.975, top=0.935, bottom=0.165, wspace=0.34, hspace=0.67)
    plot_paired(axs.flat[0], paired)
    for ax, letter, modality in zip(axs.flat[1:], "bcd", MODALITIES):
        plot_cost(ax, letter, modality, points)
    handles = [
        Line2D([], [], color=color, marker=marker, ls="none", label=policy,
               markerfacecolor=color if filled else "none", markersize=4.8)
        for policy, (color, marker, filled) in POLICIES.items()
    ]
    handles.append(Line2D([], [], color="#969FA5", lw=1.2, label="Joint frontier"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.027),
               ncols=5, frameon=False, handletextpad=0.42, columnspacing=1.3,
               title="Mode 1 · middle-cost assumptions · 2.5 loaded cells per retained cell", title_fontsize=7.3)
    fig.canvas.draw()
    if args.qa_scripts:
        sys.path.insert(0, str(args.qa_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, json_out=FIGURES / "Supplementary_Figure_S2.alignment.json")

    fig.savefig(FIGURES / "Supplementary_Figure_S2.pdf", facecolor="white",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(FIGURES / "Supplementary_Figure_S2.png", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
