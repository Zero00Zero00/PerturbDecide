
"""Build the K562 crossed-scale and repeat diagnostic from the R7 source tables."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parent
PALETTE=("#1C637A","#A24925")
FILL="#EDF2F6"
GREY="#52606D"

def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))

def show_interval(ax,y,row,idx):
    x=float(row["estimate"])
    color=PALETTE[idx]
    if row["lo"]:
        ends=[float(row[k]) for k in ("lo","hi")]
        ax.hlines(y,*ends,color=color,lw=1)
        ax.vlines(ends,y-.063,y+.063,color=color,lw=.72)
    ax.scatter(x,y,marker=("o","D")[idx],s=26,
               facecolor=color if row["lo"] else "white",edgecolor=color,linewidth=.7,zorder=4)
    return x

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir",type=Path)
    args=parser.parse_args()
    root=ROOT/"source_data"/"R7"
    ledger=[r for r in read(root/"r7_scenario_ledger.csv") if r["screen"]=="K562"]
    rows=[r for r in read(root/"r7_all_contrasts.csv") if r["screen"]=="K562" and r["budget"]=="mean"]
    lookup={(r["kind"],r["seed"],r["measure"]):r for r in rows}
    assert len(ledger)==15 and len(lookup)==len(rows)
    # Each tie rule gave the same estimates on the selected screen in these replays.
    for item in ledger:
        for suffix in ("00","11"):
            a,b=(lookup[(item["kind"],item["seed"],f"D_{tie}_{suffix}")] for tie in ("roster","variance"))
            assert all(a[k]==b[k] for k in ("estimate","lo","hi"))

    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":7.8,"axes.titlesize":8.5,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none",
                         "savefig.facecolor":"white","svg.hashsalt":"r7-k562-validation"})
    fig=plt.figure(figsize=(7.1,5.43))
    gs=fig.add_gridspec(2,2,left=.208,right=.975,top=.93,bottom=.18,hspace=.54,wspace=.40,
                          height_ratios=[.7,1.25])
    a=fig.add_subplot(gs[0,:])
    a.set_title("a   Cross-scoring on the original split and queue",loc="left",weight="bold")
    a.axvline(0,color=GREY,lw=.65)
    for y,case in enumerate(("00","01","10","11")):
        show_interval(a,y,lookup[("original","",f"D_roster_{case}")],int(case[1]))
    a.set(yticks=range(4),yticklabels=["0.50 / 0.50","0.50 / 1.00","1.00 / 0.50","1.00 / 1.00"],
          xlim=(-.021,.021),xticks=[-.02,-.01,0,.01,.02],ylim=(3.57,-.58),
          xlabel="Floor-on minus floor-off reference risk")
    a.set_ylabel("Acquisition / terminal scale")
    a.tick_params(axis="y",length=0,pad=4)
    a.spines["left"].set_visible(False)

    axes=[fig.add_subplot(gs[1,0]),fig.add_subplot(gs[1,1])]
    bounds=[float(r[k]) for r in rows if r["kind"]!="original" and r["measure"] in ("D_roster_00","D_roster_11")
             for k in ("lo","hi") if r[k]]
    limit=max(.016,float(np.ceil(max(map(abs,bounds))/.005)*.005))
    ticks=np.round(np.linspace(-limit,limit,5),3)
    for ax,kind,title,label in zip(axes,("queue","split"),("Alternative queues","Capture-block re-splits"),"bc"):
        cases=[r for r in ledger if r["kind"]==kind]
        n=len(cases)
        hits=sum(r["point_reversal_both_ties"]=="True" for r in cases)
        ax.set_title(f"{label}   {title} ({hits}/{n} reversed)",loc="left",weight="bold")
        ax.axvline(0,color=GREY,lw=.65)
        ys=[]
        for y,row in enumerate(cases):
            mark="I" if row["interval_reversal_both_ties"]=="True" else "P" if row["point_reversal_both_ties"]=="True" else "–"
            ys.append(f"{row['seed'][-2:]}  {mark}")
            if mark!="–":
                ax.axhspan(y-.41,y+.41,color=FILL,zorder=0)
            endpoints=[lookup[(kind,row["seed"],f"D_roster_{s}")] for s in ("00","11")]
            for idx,(offset,v) in enumerate(zip((-.16,.16),endpoints)):
                show_interval(ax,y+offset,v,idx)
        ax.set(ylim=(7.62,-.62),xlim=(-limit,limit),xticks=ticks,
               yticks=list(range(n)),yticklabels=ys,xlabel="Floor-on minus floor-off risk")
        ax.tick_params(axis="y",length=0,pad=4)
        ax.spines["left"].set_visible(False)
    fig.legend(handles=[Line2D([],[],ls="",marker=m,color=c,label=l,markersize=4.8)
                       for m,c,l in zip(("o","D"),PALETTE,("Scale 0.50","Scale 1.00"))],
      loc="lower center",bbox_to_anchor=(.56,.070),ncol=2,frameon=False)
    fig.text(.55,.037,"P: reversal by point estimates   I: reversal with interval support   –: no negative-to-positive reversal",
             ha="center",fontsize=7.3)
    fig.text(.55,.012,"Prespecified recurrence targets: 6/8 queues and 4/6 re-splits",
             ha="center",fontsize=7.3)
    fig.canvas.draw()
    if args.alignment_dir:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        args.alignment_dir.mkdir(parents=True,exist_ok=True)
        require_matplotlib_panel_alignment(fig,panel_ids=["a","b","c"],strict=True,
            json_out=args.alignment_dir/"FigureS6.alignment.json")
    out=ROOT.parent/"04_Figures"/"Supplementary_Figure_S6"
    fig.savefig(out.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(out.with_suffix(".png"),dpi=600)
    fig.savefig(out.with_suffix(".svg"),metadata={"Date":None})
    plt.close(fig)
    print("Figure S6 rendered",out)

if __name__=="__main__":
    main()
