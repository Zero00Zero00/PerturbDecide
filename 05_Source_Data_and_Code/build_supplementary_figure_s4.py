
"""Build Supplementary Figure S4 from the locked donor model and simulation summaries."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
from scipy.special import ndtr

from build_mode2_budget_figures import ROOT

M, V, MARGIN, SMOOTH, DEFER = 400, .002410509491346195, .25, .15, .25
STOP_GAIN = 2e-6

def loss(mean, variance):
    sd = np.sqrt(SMOOTH**2 + variance)
    p = ndtr((MARGIN-mean)/sd)-ndtr((-MARGIN-mean)/sd)
    return np.minimum(np.minimum(p, 1-p), DEFER)

def action_map(shares, costs, control_share, source_share):
    means = np.linspace(.07, .43, 121)
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    weights /= np.sqrt(np.pi)
    rows = []
    for share in shares:
        treatment = V*(1-share)*(1-control_share)
        drops = (source_share*treatment/3, (1-source_share)*treatment/3,
                 V*(1-share)*control_share/21, V*share/5)
        gains = []
        for drop in drops:
            updated = means[:,None] + nodes*np.sqrt(2*drop)
            gains.append(np.mean(loss(means,V)-loss(updated,V-drop) @ weights))
        rows.append(gains)
    rates = np.broadcast_to(np.array(rows),(len(costs),len(shares),4)).copy()
    rates[:,:,:2] /= M
    rates[:,:,3] /= (M*costs[:,None])
    return np.where(rates.max(axis=-1)<STOP_GAIN,4,rates.argmax(axis=-1))

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir",type=Path)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":7.6,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":8.2,"pdf.fonttype":42,"svg.fonttype":"none"})
    colors=["#296A73","#79A9BF","#A34526","#897082","#D8DCDD"]
    labels=["Source cells","Target cells","Shared NTC","Add donor","Stop / defer"]
    fig=plt.figure(figsize=(7.1,6.55))
    gs=fig.add_gridspec(3,2,left=.17,right=.97,top=.91,bottom=.10,wspace=.46,
                        hspace=.89,height_ratios=[.91,1.35,.70])
    shares=np.linspace(0,.90,61)
    costs=np.geomspace(.025,25,71)
    for i,(control_share,source_share) in enumerate(((.005,.55),(.35,.50))):
        ax=fig.add_subplot(gs[0,i])
        ax.pcolormesh(shares,costs,action_map(shares,costs,control_share,source_share),
                      cmap=ListedColormap(colors),norm=BoundaryNorm(np.arange(6)-.5,5),
                      shading="nearest",rasterized=True)
        ax.set(yscale="log",xlim=(0,.90),ylim=(.025,25),xticks=[0,.3,.6,.9],
               yticks=[.05,.25,1,5,25],yticklabels=["0.05","0.25","1","5","25"],
               xlabel="Donor share of variance")
        ax.set_title(f"{'a   ' if i==0 else ''}Shared NTC share {100*control_share:g}%",
                     loc="left",weight="semibold")
        if i==0:
            ax.set_ylabel("Normalized donor cost")
        else:
            ax.tick_params(labelleft=False)
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)],
               loc="upper center",bbox_to_anchor=(.56,.997),ncol=5,frameon=False,
               columnspacing=1.15,handlelength=1.25,fontsize=7.4)

    ax=fig.add_subplot(gs[1,:])
    rows=json.loads((ROOT/"source_data"/"Supplementary_Figure_S4_simulation.json").read_text(encoding="utf-8"))
    regimes={"shared_control":"NTC","source_floor":"Source","donor_heterogeneity":"Donor"}
    uses={"absolute":"equivalence","ranking":"ranking","threshold":"threshold"}
    labels_y=[f"{regimes[r['regime']]} · {uses[r['use']]}" for r in rows]
    ax.set_title("b   Decision value compared with covariance-aware allocation",loc="left",weight="semibold")
    ax.axvline(0,color="#6E7D88",lw=.65)
    ax.axhspan(2.5,5.5,color="#F1F4F6",lw=0)
    for i,r in enumerate(rows):
        gain=1000*r["paired_gain"]
        half=1960*r["MCSE"]
        ax.errorbar(gain,i,xerr=half,fmt="o",color="#166B74" if gain>0 else "#A34526",
                    ms=3,elinewidth=.85,capsize=2)
        ax.text(.955,i,f"{r['wins']} / {r['ties']} / {r['losses']}",
                transform=ax.get_yaxis_transform(),va="center",ha="right",fontsize=7.5)
    ax.text(.955,1.02,"Win / tie / loss",transform=ax.transAxes,ha="right",fontsize=7.1)
    ax.set(yticks=range(len(rows)),yticklabels=labels_y,ylim=(8.55,-.55),xlim=(-3.4,17),
           xticks=[-2,0,2,4,6,8,10],xlabel="Paired loss reduction, A4-cov minus A6 (thousandths)")
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)

    ax=fig.add_subplot(gs[2,:])
    ax.set_title("c   Variance multipliers for linear estimands",loc="left",weight="semibold")
    m=np.arange(1,11)
    ax.plot(m,np.ones(10),color="#A34526",marker="D",ms=3,label=r"Shared NTC in a mean ($1$)")
    ax.plot(m,1/m**2,color="#166B74",marker="o",ms=3,label=r"One treatment arm in a mean ($1/m^2$)")
    ax.plot(m,np.zeros(10),color="#56606C",ls="--",label=r"Shared NTC with zero-sum weights ($0$)")
    ax.set(xticks=m,ylim=(-.12,1.14),xlabel="Number of targets",ylabel="Multiplier")
    ax.legend(loc="center right",fontsize=8.6,frameon=False)
    stem=ROOT.parent/"04_Figures"/"Supplementary_Figure_S4"
    if args.alignment_dir:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        args.alignment_dir.mkdir(parents=True,exist_ok=True)
        require_matplotlib_panel_alignment(fig,panel_ids=["a1","a2","b","c"],strict=True,
             json_out=args.alignment_dir/"FigureS4.alignment.json")
    fig.savefig(stem.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(stem.with_suffix(".png"),dpi=600)
    fig.savefig(stem.with_suffix(".svg"),metadata={"Date":None})
    plt.close(fig)

if __name__=="__main__":
    main()
