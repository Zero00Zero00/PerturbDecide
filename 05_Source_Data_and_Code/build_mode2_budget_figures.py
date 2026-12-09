#!/usr/bin/env python3
"""Render Figure 4 from the archived Mode 2 figure source table."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
BUDGETS = (0, 4, 8, 16, 32)
FLOOR = "A6-ntc-floor"
SAME_FLOOR = "A4-cov-ntc-floor"
STYLES = {
    FLOOR: ("#13599D", "o", "-", 1.55),
    SAME_FLOOR: ("#9F4D10", "s", "--", 1.0),
    "Equal": ("#167064", "D", "-.", 1.0),
    "A6": ("#725088", "^", ":", 1.1),
    "A4-cov": ("#58616D", "v", "--", 0.85),
    "B0": ("#575B60", "P", "--", 0.8),
    "Always defer": ("#7F8790", "", ":", 0.95),
}
REFERENCES = ("B0", "Equal", SAME_FLOOR)
POLICIES = ("A4-cov", "A6", SAME_FLOOR, "Equal", FLOOR)


def load_source():
    path = ROOT / "source_data" / "Figure4_5_Mode2_budget_source.csv"
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["screen"], row["quantity"], row["series"], int(row["budget"]))
            if key in result:
                raise ValueError(f"Duplicate figure datum {key}")
            result[key] = tuple(float(row[k]) if row[k] else None for k in ("estimate", "ci95_low", "ci95_high"))
    return result


def style(name):
    color, marker, linestyle, linewidth = STYLES[name]
    return dict(color=color, marker=marker, linestyle=linestyle, linewidth=linewidth, markersize=3.0)


def axes_style(ax, letter, title, ylabel):
    ax.text(0.0, 1.07, letter, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom")
    ax.set_title(title, loc="left", x=0.065, pad=7)
    ax.set_ylabel(ylabel)


def risk_panel(ax, data, screen, letter, title):
    axes_style(ax, letter, title, "Held-out decision risk")
    for name in ("B0", "Always defer"):
        y = data[screen, "risk", name, 0][0]
        ax.axhline(y, **{k: v for k, v in style(name).items() if k in ("color", "linestyle", "linewidth")})
    for name in POLICIES:
        y = [data[screen, "risk", name, b][0] for b in BUDGETS]
        ax.plot(range(len(BUDGETS)), y, **style(name))
    ax.set_xticks(range(len(BUDGETS)), labels=BUDGETS)
    ax.set_xlim(-0.15, 4.15)
    ax.set_ylim(0.075, 0.333)
    ax.set_yticks([0.10, 0.15, 0.20, 0.25, 0.30])
    ax.set_xlabel("Added eight-cell packets")


def contrast_panel(ax, data, screen, letter, title):
    axes_style(ax, letter, title, "Risk difference")
    ax.axhline(0, color="#7F8790", linewidth=0.8)
    for offset, name in zip((-0.21, 0, 0.21), REFERENCES):
        color, marker, _, _ = STYLES[name]
        for x, b in enumerate(BUDGETS[1:]):
            point, low, high = data[screen, "floor_minus", name, b]
            if low is not None:
                ax.vlines(x + offset, low, high, color=color, linewidth=1.0)
                ax.hlines([low, high], x + offset - 0.037, x + offset + 0.037, color=color, linewidth=0.75)
                ax.scatter(x + offset, point, marker=marker, color=color, s=7, linewidths=0.4, zorder=4)
            else:
                ax.scatter(x + offset, point, marker=marker, s=16, edgecolors=color,
                           facecolors="white", linewidths=0.9, zorder=4)
    ax.set_xticks(range(4), labels=BUDGETS[1:])
    ax.set_xlim(-0.42, 3.42)
    ax.set_ylim(-0.175, 0.12)
    ax.set_yticks([-0.15, -0.10, -0.05, 0, 0.05, 0.10])
    ax.set_xlabel("Added eight-cell packets")


def risk_legend(fig, y):
    names = (FLOOR, SAME_FLOOR, "Equal", "A6", "A4-cov", "B0", "Always defer")
    handles = [Line2D([], [], label=("B0 (no acquisition)" if name == "B0" else name),
                      **{k: v for k, v in style(name).items() if name != "B0" or k != "marker"})
               for name in names]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=4,
               columnspacing=1.45, handlelength=1.7)


def contrast_legend(fig, y):
    handles = [
        Line2D([], [], color=STYLES[name][0], marker=STYLES[name][1], markersize=3, linestyle="none",
               label=f"vs {name}") for name in REFERENCES
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(handles),
               columnspacing=1.5, handlelength=0.8)


def export(fig, number, options):
    fig.canvas.draw()
    if options.alignment_dir:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        options.alignment_dir.mkdir(parents=True, exist_ok=True)
        report = require_matplotlib_panel_alignment(fig, strict=True)
        (options.alignment_dir / f"Figure{number}.alignment.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    output = ROOT.parent / "04_Figures" / f"Figure{number}"
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(output.with_suffix(".png"), dpi=600)
    fig.savefig(output.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir", type=Path, help="Run the optional rendered alignment audit.")
    options = parser.parse_args()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "axes.linewidth": 0.65,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 6.7, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "perturbdecide-mode2", "savefig.facecolor": "white",
    })
    data = load_source()
    fig, axes = plt.subplots(1, 2, figsize=(7.04, 3.18))
    fig.subplots_adjust(left=0.093, right=0.980, bottom=0.33, top=0.87, wspace=0.36)
    risk_panel(axes[0], data, "K562", "a", "K562 joint acquisition")
    contrast_panel(axes[1], data, "K562", "b", "A6-ntc-floor minus comparator")
    risk_legend(fig, 0.098)
    contrast_legend(fig, 0.012)
    export(fig, 4, options)

if __name__ == "__main__":
    main()
