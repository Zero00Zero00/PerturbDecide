"""Build the whole-well comparison from the frozen replay and paired-error tables."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "source_data" / "C2_DRUGseq"
FIG_DIR = ROOT.parent / "04_Figures"
BLUE, TEAL, GRAY = "#13599D", "#167064", "#52606D"
ORANGE, PURPLE = "#A84E27", "#6B4C9A"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7,
    "axes.titlesize": 8, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65,
    "legend.fontsize": 6.5, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def source(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def title(ax, letter, words):
    ax.set_title(f"{letter}   {words}", loc="left", fontweight="bold", pad=7)


def panel_design(ax):
    title(ax, "a", "One well, four program scores")
    ax.set(xlim=(-0.5, 10.9), ylim=(0, 10))
    ax.axis("off")
    for i, (name, sub, fill, ink) in enumerate([
        ("W1", "Fit only", "#E9EEF2", GRAY),
        ("W2", "Evaluate", "#D9EFEA", TEAL),
        ("W3", "Evaluate", "#DCE8F5", BLUE),
    ]):
        x = 3.7*i
        ax.text(x+1.35, 9.25, name, ha="center", va="center", weight="bold", color=ink)
        ax.text(x+1.35, 8.30, sub, ha="center", va="center", color=GRAY)
        for j in range(3):
            y = 6.7-1.35*j
            ax.add_patch(FancyBboxPatch((x,y),2.7,1, boxstyle="round,pad=0.06",
                                        fc=fill,ec=ink,lw=0.7))
            if i==0:
                ax.text(x+1.35,y+0.5,f"Fit plate {j+1}",ha="center",va="center",color=GRAY)
            else:
                for k,(lab,col) in enumerate(zip("IAR",(GRAY,TEAL,ORANGE))):
                    sx=x+0.28+k*0.77
                    ax.add_patch(Rectangle((sx,y+0.18),0.59,0.64,fc=col,ec="none"))
                    ax.text(sx+0.295,y+0.50,lab,ha="center",va="center",color="white",weight="bold")
    ax.text(5.08,3.20,"Plate-matched DMSO within each box",ha="center",va="center",color=GRAY)
    ax.annotate("",xy=(3.62,6.9),xytext=(2.73,6.9),arrowprops=dict(arrowstyle="->",color=GRAY,lw=0.8))
    ax.annotate("",xy=(8.95,2.1),xytext=(5.15,2.1),arrowprops=dict(arrowstyle="<->",ls="--",color=BLUE,lw=0.8))
    ax.text(7.06,1.38,"Other-day rescoring of fixed calls",ha="center",va="center",color=BLUE)
    ax.text(5.10,0.38,"I pilot     A acquisition     R same-day reference",ha="center",va="center",color=GRAY)


def panel_precision(ax, wins, means, days):
    title(ax, "b", "What does a control well improve?")
    ax.axvline(0, color=GRAY, lw=.7)
    names = ["single_target", "mean5", "zerosum"]
    ys = np.arange(3)[::-1]
    for offset, (day, color, _) in zip([.23,-.23], days):
        m1 = day["m1_estimands"]
        vals = [m1[f"{name}_pred_ntc_minus_trt_pp_median"] for name in names]
        ax.barh(ys+offset, vals, .25, color=color, zorder=2)
        for y,v in zip(ys,vals):
            ax.text(v+(.22 if v>0 else -.22),y+offset,f"{v:+.1f}",ha="left" if v>0 else "right",va="center",color=color,fontsize=6.5)
    ax.set(yticks=ys,yticklabels=["Single condition", "Five-condition mean", "Zero-sum contrast"],
           xlim=(-8,10), xticks=[-5,0,5,10], ylim=(-.50,2.50))
    ax.set_xlabel("Predicted variance drop, DMSO − treatment (pp)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    wins.axvline(50,ls="--",lw=.7,color=GRAY)
    for y, (day, color, name) in zip([1,0],days):
        with (DATA/f"{name.lower()}_paired_precision.tsv").open(encoding="utf-8",newline="") as stream:
            paired = list(csv.DictReader(stream,delimiter="\t"))
        for short, marker, fill, offset, key in [
            ("within","o",color,.17,"within_day_R_mean5_pct_favor_ntc"),
            ("cross","D","white",-.17,"cross_day_9well_R_mean5_pct_favor_ntc"),
        ]:
            rows=[r for r in paired if r["reference"]==short]
            assert len(rows)==2400
            pos = sum(float(r["treatment_minus_control_squared_error"])>0 for r in rows)
            val = pos/len(rows)*100
            assert np.isclose(val,day["m1_estimands"][key],rtol=0,atol=1e-12)
            wins.scatter(val,y+offset,marker=marker,facecolors=fill,edgecolors=color,s=24,zorder=3)
            wins.text(val+2.5,y+offset,f"{val:.1f}%",va="center",color=color,fontsize=6.5)
            delta = 1000*np.mean([float(r["treatment_minus_control_squared_error"]) for r in rows])
            means.scatter(.24,y+offset,marker=marker,facecolors=fill,edgecolors=color,s=22,zorder=3)
            means.text(.37,y+offset,f"{delta:+.3f}".replace("-", "−"),va="center",
                       color=ORANGE if delta<0 else color,fontsize=6.7)
    wins.set(xlim=(47,89),xticks=[50,60,70,80],ylim=(-.57,1.62),yticks=[1,0],yticklabels=["W2","W3"])
    means.set(xlim=(0,1),xticks=[],ylim=(-.57,1.62),yticks=[])
    means.spines["bottom"].set_linewidth(.65)
    wins.set_xlabel("DMSO wins (%)")
    means.set_xlabel("Mean error diff. ×10³")
    for panel in (wins,means):
        panel.tick_params(axis="y",length=0)
        panel.spines["left"].set_visible(False)
    marker_key = [
        Line2D([],[],marker="o",color=GRAY,lw=0,markersize=4,label="Same day"),
        Line2D([],[],marker="D",markerfacecolor="white",color=GRAY,lw=0,markersize=4,label="Other day"),
    ]
    wins.legend(handles=marker_key,bbox_to_anchor=(.02,1.04),loc="lower left",ncol=2,
                frameon=False,handlelength=1, borderpad=0, labelspacing=.32)


def panel_trajectories(left, right, days):
    title(left, "c", "Loss over the well budget")
    styles = [
        ("B0","Pilot",GRAY,"--",None), ("Equal","Equal",TEAL,"-.","d"),
        ("A4-cov-floor","Precision + floor",ORANGE,"-","s"),
        ("A6","Decision",PURPLE,":","^"), ("A6-floor","Decision + floor",BLUE,"-","o"),
    ]
    budgets = [0,4,8,16,32]
    for j, (ax,(day,color,name)) in enumerate(zip((left,right),days)):
        for key,label,col,ls,m in styles:
            vals=[day["m2_primary_risks_within"][key][str(b)] for b in budgets]
            ax.plot(range(5),vals,label=label,color=col,ls=ls,marker=m,ms=3.2,
                    lw=1.6 if key=="A6-floor" else 1.12,
                    alpha=.84 if key in ("A4-cov-floor","A6-floor") else 1)
        ax.set(xticks=range(5),xticklabels=budgets,ylim=(.072,.178),yticks=[.08,.10,.12,.14,.16])
        ax.text(.51,.96,f"{name}  (scale {day['s0']:.1f})",transform=ax.transAxes,ha="center",
                va="top",color=color,weight="bold",fontsize=6.5)
        if j:
            ax.tick_params(axis="y",labelleft=False)
        else:
            ax.set_ylabel("Same-day reference loss")
    return left.get_legend_handles_labels()


def panel_contrasts(ax, days):
    title(ax,"d","Where did loss fall?")
    keys=[("B0","vs Pilot"),("Equal","vs Equal"),("A4floor","vs Precision + floor"),("A6","Floor on vs off")]
    for row, (key,label) in enumerate(keys):
        y=4-row
        for offset,(day,color,name) in zip((.17,-.17),days):
            v=day["m2_contrasts_by_ref"]
            local=v["within_primary_4tau"][f"A6floor_minus_{key}"]
            other=v["cross_day_9well_4tau"][f"A6floor_minus_{key}"]
            ax.plot([local,other],[y+offset,y+offset],lw=.65,color=color,alpha=.6)
            ax.scatter(local,y+offset,marker="o",s=20,color=color,zorder=3)
            ax.scatter(other,y+offset,marker="D",s=19,facecolors="white",edgecolors=color,zorder=4)
    for y,(day,color,name) in zip((.19,-.11),days):
        _,lo,hi=day["m2_factorial_summary"]["within_primary_4tau"]["alt8_D00_median_minmax"]
        ax.plot([lo,hi],[y,y],color=color,marker="|",ms=6,lw=1.4)
    ax.axvline(0,lw=.7,color=GRAY)
    ax.axhline(.48,lw=.65,color="#CDD5DC")
    ax.set(xlim=(-.074,.014),ylim=(-.52,4.65),yticks=[4,3,2,1,0],
           yticklabels=[k[1] for k in keys]+["8-queue floor range"],xticks=[-.06,-.04,-.02,0,.01])
    ax.set_xlabel("Four-budget loss difference")
    ax.text(-.073,4.47,"Original queues",fontsize=6.5,color=GRAY)
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)


def main():
    days=[(source("w2_summary.json"),TEAL,"W2"),(source("w3_summary.json"),BLUE,"W3")]
    fig=plt.figure(figsize=(7.4,6.45))
    g=fig.add_gridspec(2,2,left=.105,right=.976,top=.944,bottom=.148,
                       wspace=.50,hspace=.50,height_ratios=[1.07,1])
    design=fig.add_subplot(g[0,0])
    panel_design(design)
    b=g[0,1].subgridspec(2,1,hspace=.99,height_ratios=[1.1,1])
    b_lower=b[1].subgridspec(1,2,wspace=.35)
    panel_precision(fig.add_subplot(b[0]),fig.add_subplot(b_lower[0]),fig.add_subplot(b_lower[1]),days)
    c=g[1,0].subgridspec(1,2,wspace=.18)
    left,right=fig.add_subplot(c[0]),fig.add_subplot(c[1])
    handles,labels=panel_trajectories(left,right,days)
    panel_contrasts(fig.add_subplot(g[1,1]),days)
    bounds=[a.get_position() for a in (left,right)]
    assert abs(bounds[0].y0-bounds[1].y0)<1e-9 and abs(bounds[0].width-bounds[1].width)<1e-9
    x=(bounds[0].x0+bounds[1].x1)/2
    fig.text(x,.103,"Added whole wells",ha="center",fontsize=7)
    fig.legend(handles,labels,bbox_to_anchor=(x,.027),loc="lower center",ncol=2,frameon=False,
               columnspacing=.9,handlelength=1.5,labelspacing=.26)
    fig.text(.79,.065,"W2: full-scale floor contrast changes sign.",ha="center",fontsize=6.5,color=GRAY)
    fig.text(.79,.041,"W3: the two scale levels coincide.",ha="center",fontsize=6.5,color=GRAY)
    FIG_DIR.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf","svg","tiff"):
        metadata = {"CreationDate":None,"ModDate":None} if ext=="pdf" else None
        fig.savefig(FIG_DIR/f"Figure7.{ext}",dpi=600,metadata=metadata,
                    **({"pil_kwargs":{"compression":"tiff_lzw"}} if ext=="tiff" else {}))
    plt.close(fig)


if __name__ == "__main__":
    main()


