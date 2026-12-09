"""Render CD4 readout eligibility, drift and null diagnostics from archived summaries."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from build_mode2_budget_figures import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir",type=Path)
    args=parser.parse_args()
    data=json.loads((ROOT/"source_data"/"Supplementary_Figure_S1_source.json").read_text(encoding="utf8"))
    teal,rust,slate="#167064","#A84E27","#56606C"
    plt.rcParams.update({"font.family":"Arial","font.size":7.4,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"svg.fonttype":"none"})
    fig=plt.figure(figsize=(7.1,5.6))
    g=fig.add_gridspec(2,2,left=.16,right=.97,top=.93,bottom=.14,wspace=.66,hspace=.80)
    a,b,c=fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1]),fig.add_subplot(g[1,:])
    a.set_title("a   Program eligibility in development controls",loc="left",fontweight="bold")
    x=np.arange(3)
    a.axhline(100*data["gate"]/data["members"],ls="--",lw=.8,color=slate)
    counts=np.asarray(data["detectable_IL2_STAT5"])
    for i,marker in enumerate(("D","^","s")):
        a.scatter(x+(i-1)*.14,100*counts[:,i]/data["members"],marker=marker,s=18,color=teal)
    a.scatter(x,data["M5890_pooled_percent"],marker="x",s=22,color=rust,label="M5890 pooled")
    a.text(.03,.07,"IL2–STAT5 gate: 160 of 199",transform=a.transAxes,fontsize=7)
    a.set(xticks=x,xticklabels=["Rest","8 h","48 h"],xlim=(-.42,2.42),ylim=(75,93),
          ylabel="Members with CPM ≥1 (%)")
    a.legend(handles=[Line2D([],[],color=teal,ls="",marker=m,label=l,ms=4)
                      for m,l in [("D","Pooled"),("^","D1"),("s","D3")]]
                      +[Line2D([],[],color=rust,ls="",marker="x",label="M5890 pooled",ms=4)],
             loc="upper left",ncol=2,frameon=False,fontsize=6.7)

    b.set_title("b   Aggregate counts before logging",loc="left",fontweight="bold")
    b.axvspan(-.025,.025,color="#e8f2ee",zorder=0)
    b.axvline(0,color=slate,lw=.7)
    for i,(lbl,mid,lo,hi,n) in enumerate(data["anchor_drift"]):
        color=rust if i<2 else teal
        b.hlines(i,lo,hi,color=color,lw=1.2)
        b.scatter(mid,i,color=color,s=17,zorder=3)
        b.text(.05,i,f"{n}/81",color=color,va="center",fontsize=7)
    b.set(yticks=range(5),yticklabels=[r[0] for r in data["anchor_drift"]],
          xlim=(-.25,.105),ylim=(4.53,-.63),xlabel="Score drift (median and 5th–95th percentiles)")
    b.tick_params(axis="y",length=0)

    c.set_title("c   C1 null audit and low-depth coverage",loc="left",fontweight="bold")
    for position,color,style in [(5,teal,"-."),(6,slate,"--"),(8,rust,":")]:
        c.axvline(position,color=color,ls=style,lw=.9)
    for i,(label,est,upper) in enumerate(data["null_audit"]):
        if est is not None:
            c.hlines(i,est,upper,lw=1.2,color=teal)
            c.scatter(est,i,s=18,color=teal)
        c.scatter(upper,i,s=36,color=slate,marker="|",linewidths=1.3)
    c.set(yticks=range(6),yticklabels=[r[0] for r in data["null_audit"]],
          xlim=(2.7,8.35),ylim=(5.53,-.55),xlabel="False discovery rate (%)")
    c.legend(handles=[Line2D([],[],ls="",marker="o",color=teal,ms=4,label="Estimate"),
                      Line2D([],[],ls="",marker="|",color=slate,ms=7,label="95% upper bound"),
                      Line2D([],[],ls="-.",color=teal,label="5% nominal"),
                      Line2D([],[],ls="--",color=slate,label="6% estimate gate"),
                      Line2D([],[],ls=":",color=rust,label="8% bound gate")],
             loc="lower left",bbox_to_anchor=(-.02,-.51),ncol=5,frameon=False,
             handlelength=1.35,columnspacing=1.15,fontsize=6.8)
    c.text(.02,.06,"20-cell coverage: 89.42%  |  required: 90%",transform=c.transAxes,
           va="bottom",fontsize=7.2)
    fig.canvas.draw()
    if args.alignment_dir:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        report=require_matplotlib_panel_alignment(fig,strict=True)
        (args.alignment_dir/"Supplementary_Figure_S1.alignment.json").write_text(
            json.dumps(report,indent=2)+"\n",encoding="utf8")
    out=ROOT.parent/"04_Figures"/"Supplementary_Figure_S1"
    fig.savefig(out.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(out.with_suffix(".png"),dpi=600)


if __name__=="__main__":
    main()
