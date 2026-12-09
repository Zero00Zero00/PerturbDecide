"""Plot the original factorials and every exploratory fixed-path terminal change."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from build_external_figure5 import read_csv

ROOT = Path(__file__).resolve().parent
SCREENS = ("K562", "RPE1", "HepG2")
COLORS = ("#155B8F", "#A44B2E")


def interval(row, keys):
    return tuple(float(row[key]) for key in keys)


def initialize(ax, label, title):
    ax.set_title(f"{label}   {title}", loc="left", fontsize=8.2, weight="bold")
    ax.axvline(0, color="#9AA2A9", lw=.65, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def mark(ax, x, y, lo, hi, path):
    ax.hlines(y, lo, hi, color=COLORS[path], lw=.85)
    ax.plot(x, y, marker=("o", "D")[path], color=COLORS[path], ms=3.2, ls="none")


def draw(output):
    data = ROOT / "source_data" / "R7"
    original = {(r["screen"], r["measure"]): r for r in read_csv(data/"r7_all_contrasts.csv")
                if r["kind"] == "original" and r["budget"] == "mean"}
    repeats = read_csv(data/"r9_fixed_path_cross_scoring.csv")
    assert len(repeats) == 42
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 7.3, "axes.spines.right": False, "axes.spines.top": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "perturbdecide-s7"})
    fig = plt.figure(figsize=(7.1, 7.85))
    outer = fig.add_gridspec(2, 1, left=.11, right=.975, top=.94, bottom=.115,
                            height_ratios=(1, 3.45), hspace=.38)
    first = outer[0].subgridspec(1, 3, wspace=.51)
    repeats_grid = outer[1].subgridspec(3, 2, wspace=.28, hspace=.52)
    for j, screen in enumerate(SCREENS):
        ax = fig.add_subplot(first[0,j])
        initialize(ax, "abc"[j], f"{screen} original")
        ax.axhspan(-.43, 1.43, color="#EBF1F6", lw=0, zorder=-1)
        for i, key in enumerate(("00","01","10","11")):
            r = original[(screen,f"D_roster_{key}")]
            x,lo,hi = interval(r,("estimate","lo","hi"))
            mark(ax,x,i,lo,hi,int(key[0]))
        ax.set(xlim=(-.027,.026), xticks=(-.02,0,.02),
               yticks=range(4), yticklabels=("0 / 0","0 / 1","1 / 0","1 / 1"), ylim=(3.5,-.55))
        if j == 0:
            ax.set_ylabel("Acquisition / terminal scale")
        if j == 1:
            ax.set_xlabel("Floor-on minus floor-off loss")

    limits = (min(float(r[f"terminal_at_{path}_lo"]) for r in repeats for path in (0,1)),
              max(float(r[f"terminal_at_{path}_hi"]) for r in repeats for path in (0,1)))
    margin = .003
    for i, screen in enumerate(SCREENS):
        for j, (kind, desc) in enumerate((("queue","queues"),("split","re-splits"))):
            ax = fig.add_subplot(repeats_grid[i,j])
            initialize(ax, "defghi"[2*i+j], f"{screen} {desc}")
            rows = sorted((r for r in repeats if r["screen"] == screen and r["kind"] == kind),
                          key=lambda r: int(r["seed"]))
            assert len(rows) == (8 if kind == "queue" else 6)
            for k,row in enumerate(rows):
                for path,offset in ((0,-.16), (1,.16)):
                    estimate,lo,hi = interval(row, tuple(f"terminal_at_{path}_{key}" for key in ("estimate","lo","hi")))
                    mark(ax,estimate,k+offset,lo,hi,path)
            ax.set(xlim=(limits[0]-margin,limits[1]+margin), yticks=range(len(rows)),
                   yticklabels=[r["seed"][-2:] for r in rows], ylim=(len(rows)-.52,-.48))
            ax.tick_params(axis="x", labelbottom=i == 2)
    fig.text(.54,.067,"Paired change in the floor contrast when the terminal scale increases to one",
             ha="center",fontsize=7.5)
    handles = [Line2D([],[],ls="none",marker=marker,color=color,label=label,ms=4)
               for marker,color,label in (("o",COLORS[0],"Original-scale acquisition path"),
                                          ("D",COLORS[1],"Scale-one acquisition path"))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.54,.011),ncol=2,frameon=False)
    for extension in (".pdf",".png",".svg"):
        metadata = {".pdf":{"CreationDate":None,"ModDate":None},".svg":{"Date":None}}.get(extension)
        fig.savefig(output.with_suffix(extension),dpi=600,metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT.parent/"04_Figures"/"Supplementary_Figure_S7")
    draw(parser.parse_args().output)

