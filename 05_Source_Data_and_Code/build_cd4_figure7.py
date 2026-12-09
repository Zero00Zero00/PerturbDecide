"""Build the CD4 acquisition, action and blind confirmation figure."""
from argparse import ArgumentParser
import json
from math import erf, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from build_mode2_budget_figures import ROOT, export


def equivalence_probability(mean, se):
    scale = sqrt(.15**2 + se**2)
    return .5 * (erf((.25 - mean) / (sqrt(2) * scale))
                 - erf((-.25 - mean) / (sqrt(2) * scale)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir", type=Path)
    args = parser.parse_args()
    data = json.loads((ROOT / "source_data" / "Figure6_CD4_stopping.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 8.6,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.1, 4.4))
    fig.subplots_adjust(left=.17, right=.97, bottom=.15, top=.91, wspace=.48, hspace=.76)
    blue, slate, teal = "#13599D", "#56606C", "#167064"
    a.set_title("a   Which guides were sampled in replay?", loc="left", fontweight="bold")
    pairs = list(data["overlap"].values())
    a.barh([0, 1], [v["jaccard"] for v in pairs], color=blue, height=.36)
    for i, v in enumerate(pairs):
        a.text(v["jaccard"]+.013, i, f"{v['intersection']}/{v['union']}", va="center")
    a.set(yticks=[0,1], yticklabels=["Rest → 8 h", "8 h → 48 h"], xlim=(0,1), xticks=[0,.25,.5,.75,1],
          xlabel="Jaccard overlap of A4 and A6")
    a.invert_yaxis()
    b.set_title("b   The terminal action vectors converge", loc="left", fontweight="bold")
    x = np.arange(3)
    for offset, h, color in [(-.17, "0.15", blue), (.17, "0.10", "#91A8BB")]:
        values = data["deferred"][h]
        b.bar(x+offset, values, width=.31, color=color, label=f"h = {h}")
        for i, value in enumerate(values):
            b.text(i+offset, value+.22, str(value), ha="center", fontsize=7)
    b.set(xticks=x, xticklabels=["Initial", "A4", "A6"], ylim=(0,15), ylabel="Deferred of 800")
    pilot_equivalent = data["n_tasks"] - data["deferred"]["0.15"][0]
    b.text(.02,.94,f"Pilot: {pilot_equivalent}/{data['n_tasks']} equivalent",
           va="top",fontsize=7,transform=b.transAxes)
    b.legend(loc="upper right", frameon=False, fontsize=7)
    c.set_title("c   Three actions cross the boundary", loc="left", fontweight="bold")
    c.axvspan(.69, .75, color="#EDF1F4")
    c.axvline(.75, lw=.85, ls=":", color=slate)
    for i, case in enumerate(data["cases"]):
        p4, p6 = [equivalence_probability(case[k]["posterior_mean"], case[k]["posterior_se"])
                  for k in ("A4", "A6")]
        c.plot([p4,p6], [i,i], color=slate, lw=1)
        c.scatter(p4,i,s=18,color=slate, label="A4" if i==0 else None)
        c.scatter(p6,i,s=22,marker="D",color=blue,label="A6" if i==0 else None)
    c.set(yticks=range(3), yticklabels=[r["guide"] for r in data["cases"]],
          xlim=(.69,.85), ylim=(2.65,-.78), xlabel="Smoothed equivalence probability (zoomed)")
    c.legend(loc="upper right", ncol=2, frameon=False, fontsize=7)
    d.set_title("d   The gain bound supports stopping", loc="left", fontweight="bold")
    anchor, bound = data["anchor"], data["bound"]
    d.barh([0,1], [bound,anchor], color=[teal, slate], height=.36)
    d.text(bound+.00025, 0, f"{bound:.6f}  ({100*bound/anchor:.2f}% of target)", va="center",fontsize=7.5)
    d.text(anchor-.0003, 1, f"{anchor:.6f}", va="center", ha="right", color="white")
    d.set(yticks=[0,1], yticklabels=["Directional bound", "Confirmation target"], xlim=(0,.011),
          xticks=[0,.005,.010], xlabel="Mean gain in loss units")
    d.invert_yaxis()
    export(fig, 7, args)


if __name__ == "__main__":
    main()
