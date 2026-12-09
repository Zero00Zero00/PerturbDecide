"""Build the design, known-truth and K562 panels from packaged inputs."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from build_mode2_budget_figures import ROOT, export, load_source, risk_panel, contrast_panel
from build_mode2_budget_figures import FLOOR, POLICIES, REFERENCES, SAME_FLOOR, STYLES, style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DATA = ROOT / "source_data"
BLUE, TEAL, ORANGE = "#13599D", "#167064", "#A84E27"

def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))["results"]

def title(ax, letter, name):
    ax.set_title(f"{letter}   {name}", loc="left", fontweight="bold", pad=7)

def design(options):
    fig, axs = plt.subplots(2, 2, figsize=(7.06, 4.55))
    fig.subplots_adjust(left=.115, right=.97, top=.92, bottom=.13, hspace=.56, wspace=.46)
    a, b, c, d = axs.flat
    title(a, "a", "One control enters every contrast")
    a.set(xlim=(0,1),ylim=(0,1))
    a.axis("off")
    a.text(.50,.79,"Shared NTC",ha="center",color=TEAL,weight="bold",
           bbox=dict(boxstyle="round,pad=.26",facecolor="#DFEFEB",edgecolor="none"))
    for i, x in enumerate(np.linspace(.10,.90,5),1):
        a.annotate("",(x,.40),(.50,.70),
                   arrowprops=dict(arrowstyle="->",color="#84909A",lw=.75))
        a.text(x,.25,f"T{i} − C",ha="center",color=BLUE,fontsize=7.3)
    a.text(.5,.055,"A packet adds cells to one treatment or to C",ha="center",fontsize=7)
    title(b,"b","One shared control estimate")
    b.axis("off")
    for i in range(5):
        for j in range(5):
            b.scatter(.09+j*.065,.78-i*.146,marker="s",s=90,
                      color="#7ebcaf" if i!=j else "#3b8e80",transform=b.transAxes)
    for y,color,label in [(0.07,"#3b8e80",r"$V_{e,j}+V_c$"),(-0.11,"#7ebcaf",r"$V_c$")]:
        b.scatter(.06,y,marker="s",s=22,c=color,transform=b.transAxes,clip_on=False)
        b.text(.11,y,label,va="center",transform=b.transAxes,fontsize=8,clip_on=False)
    for i,(name,weights) in enumerate([("Single target","1  0  0  0  0"),
               ("Panel mean","0.2  0.2  0.2  0.2  0.2"),("Zero-sum contrast","+1  −1  0  0  0")]):
        y=.82-i*.27
        b.text(.48,y,name,transform=b.transAxes,fontweight="bold")
        b.text(.48,y-.12,weights,transform=b.transAxes,fontsize=7)
    title(c, "c", "The estimand sets the leverage")
    m = np.arange(1, 6)
    c.plot(m, 1/m**2, "o-", color=BLUE, label="One treatment arm")
    c.plot(m, np.ones_like(m), "s-", color=TEAL, label="Shared NTC")
    c.set(xlabel="Targets in an equal-weight mean", ylabel="Variance-reduction multiplier",
          xticks=m, ylim=(-.03, 1.12))
    c.text(4.25,.79,"Shared NTC (= 1)",color=TEAL,ha="center",fontsize=7)
    c.text(3.6,.26,"One treatment (1/m²)",color=BLUE,ha="center",fontsize=7)
    title(d, "d", "Evaluate decisions on a held-out reference")
    d.axis("off")
    stages = [
        (.20, .79, "Fit and pilot", r"$I_{\mathrm{fit}}$ and $I_{\mathrm{pilot}}$"),
        (.80, .79, "Acquire (A)", "Update by policy"),
        (.80, .40, "Fix actions", "Lock final calls"),
        (.20, .40, "Held-out reference (R)", "Score every policy"),
    ]
    for x, y, label, detail in stages:
        d.text(x, y, f"{label}\n{detail}", transform=d.transAxes, ha="center", va="center",
               fontsize=7.2, linespacing=1.3, color=BLUE if x < .5 else TEAL,
               bbox=dict(boxstyle="round,pad=.35", facecolor="#EDF4F5", edgecolor="none"))
    for start, end in [((.39,.79),(.61,.79)), ((.80,.67),(.80,.53)), ((.61,.40),(.44,.40))]:
        d.annotate("", end, start, xycoords="axes fraction",
                   arrowprops=dict(arrowstyle="->", color="#84909A", lw=.75))
    d.annotate("", (.20,.53), (.20,.67), xycoords="axes fraction",
               arrowprops=dict(arrowstyle="->", color="#84909A", lw=.75, linestyle="--"))
    d.text(.25,.60,"B0",ha="left",va="center",fontsize=7,transform=d.transAxes,color="#52606D")
    d.annotate("",(.80,.19),(.80,.27),xycoords="axes fraction",
               arrowprops=dict(arrowstyle="->",color="#84909A",lw=.75))
    d.text(.80,.035,"Bound confirmation gain",transform=d.transAxes,ha="center",va="center",
           fontsize=7,color=TEAL,bbox=dict(boxstyle="round,pad=.3",facecolor="#EDF4F5",edgecolor="none"))
    d.text(.20,.035,"Compare on the same R",transform=d.transAxes,ha="center",va="center",
           fontsize=6.8,color="#52606D")
    export(fig, 1, options)

def known_truth(options):
    j = load_json("two_layer_identification_results.json")
    k = load_json("step5_alignment_results.json")
    fig, axs = plt.subplots(2, 2, figsize=(7.08, 5.5))
    fig.subplots_adjust(left=.16,right=.97,top=.92,bottom=.14,hspace=.68,wspace=.55)
    a,b,c,d=axs.flat
    title(a,"a","The terminal action boundary")
    pi=np.linspace(0,1,501)
    a.axvspan(.25,.75,color="#EDF1F4",lw=0)
    a.plot(pi,pi,color=ORANGE,label="Divergent")
    a.plot(pi,1-pi,color=BLUE,label="Equivalent")
    a.axhline(.25,color=TEAL,ls="--",label="Defer")
    a.set(xlabel="Smoothed equivalence probability",ylabel="Expected loss",
          ylim=(0,1),xlim=(0,1),xticks=[0,.25,.5,.75,1])
    a.legend(loc="upper center",fontsize=7)
    title(b,"b","Shared covariance redirects packets")
    for show_form,marker,offset,color in [("known","o",-.10,BLUE),("plug_in","s",.10,TEAL)]:
        for i,case in enumerate(("A1","A2","A3")):
            row=j[case][show_form]["policies"]
            before=row["A4-diag"]["ntc_packets"]
            after=row["A4-cov"]["ntc_packets"]
            b.plot([before,after],[i+offset]*2,color=color,lw=1.2)
            b.scatter(before,i+offset,marker=marker,facecolor="white",edgecolor=color,s=24,zorder=4)
            b.scatter(after,i+offset,marker=marker,color=color,s=13,zorder=5)
    b.set(xlim=(-.20,3.28),xticks=[0,1,2,3],yticks=range(3),
          yticklabels=["Scarce NTC","Abundant NTC","Zero-sum"],ylim=(2.5,-.5),
          xlabel="Mean NTC packets out of four")
    b.text(.99,.97,"Open: diagonal  Filled: full covariance",transform=b.transAxes,
           va="top",ha="right",fontsize=7)
    b.text(.99,.08,"Circle: known  Square: plug-in",transform=b.transAxes,
           va="bottom",ha="right",fontsize=7)

    title(c,"c","Precision and decision gains separate")
    c.axhline(0,color="#6A7884",lw=.75)
    c.axvline(0,color="#6A7884",lw=.75)
    c.axvspan(0,3,ymin=0,ymax=.82,color="#eaf4f1",zorder=0)
    for case,color in [("B1",TEAL),("B2",ORANGE)]:
        for form,marker in [("known","o"),("plug_in","s")]:
            row=j[case][form]
            values=[]
            for metric in ("mse","loss"):
                delta=row[f"paired_{metric}_candidate_minus_baseline"]
                denominator=row["policies"][row["baseline"]][metric]["mean"]
                values.append([100*delta["mean"]/denominator,*(100*v/denominator for v in delta["ci95"])])
            (x,xlo,xhi),(y,ylo,yhi)=values
            c.hlines(y,xlo,xhi,color=color,lw=.85)
            c.vlines(x,ylo,yhi,color=color,lw=.85)
            c.scatter(x,y,marker=marker,color=color,s=23,zorder=4)
    c.scatter(0,0,marker="D",s=22,c="#5c6064",zorder=5)
    c.annotate("B3 tie",(0,0),(.25,.25),fontsize=7,color="#5c6064")
    c.set(xlabel="Relative MSE change (%)",ylabel="Relative loss change (%)",
          xlim=(-1.8,3),ylim=(-2.35,.48))
    title(d,"d","Decision value versus Wald power")
    d.axvline(0,color="#58616D",lw=.65)
    settings=["central","epsilon_0.20","epsilon_0.30","h_0.10","h_0.20","defer_0.15","defer_0.35"]
    for off,case,form,color,mk in [(-.23,"B1","known",TEAL,"o"),(-.075,"B1","plug_in",TEAL,"s"),
                                  (.075,"B2","known",ORANGE,"o"),(.23,"B2","plug_in",ORANGE,"s")]:
        for i,setting in enumerate(settings):
            row=k[case][setting][form]["paired_loss"]["A6_minus_A5"]
            d.hlines(i+off,*[1000*v for v in row["ci95"]],color=color,lw=.8)
            d.scatter(1000*row["mean"],i+off,c=color,marker=mk,s=12,zorder=3)
    d.set_yticks(range(7),["Central","Margin 0.20","Margin 0.30","Smoothing 0.10","Smoothing 0.20","Defer cost 0.15","Defer cost 0.35"])
    d.invert_yaxis()
    d.set_xlabel(r"Decision loss difference ($\times 10^{-3}$)",fontsize=8.6)
    fig.text(.325,.045,"Marginal paired 95% MC intervals",ha="center",fontsize=6.5,color="#52606D")
    fig.legend(handles=[Line2D([],[],color=color,marker=mk,ls="",label=f"{label} {form}",markersize=3)
                        for label,color in [("B1",TEAL),("B2",ORANGE)] for form,mk in [("known","o"),("plug-in","s")]],
               loc="lower right",bbox_to_anchor=(.98,.014),ncol=2,fontsize=6.4)
    export(fig,3,options)

def k562(options):
    with (DATA/"step10_phase1_contrasts.csv").open(encoding="utf-8",newline="") as stream:
        rows={r["mode"]:r for r in csv.DictReader(stream) if r["normalization"]=="SDI"
              and r["budget_packets"]=="4" and (r["left"],r["right"])==("A6","A4-cov")}
    fig = plt.figure(figsize=(7.04,6.65))
    gs = fig.add_gridspec(4,2,left=.12,right=.98,bottom=.095,top=.94,hspace=.61,wspace=.43,
                          height_ratios=[1,1.17,.32,.68])
    info, a, b, c, path = (fig.add_subplot(gs[i,j]) for i,j in [(0,0),(0,1),(1,0),(1,1),(3,slice(None))])
    title(a,"b","The ranking reverses at four packets")
    a.axvline(0,color="#58616D",lw=.65)
    for i,key in enumerate(("disjoint_sliced","whole_transcriptome_joint")):
        point,lo,hi=[float(rows[key][q]) for q in ("delta_risk","ci95_low","ci95_high")]
        a.hlines(i,lo,hi,color=BLUE,lw=1)
        a.scatter(point,i,c=BLUE,s=26,zorder=3)
        a.text(point,i-.36,f"{point:+.3f}",ha="center",fontsize=7)
    a.set(yticks=[0,1],yticklabels=["Restricted","Joint"],ylim=(1.47,-.65),
          xlim=(-.046,.046), xlabel="Risk difference (decision minus precision)")
    title(info,"a","One packet, different readouts")
    info.axis("off")
    for row, label, fill in [(0,"Restricted",[1,0,0,0]),(1,"Joint",[1,1,1,1])]:
        y=.64-row*.32
        info.text(.04,y,label,va="center",transform=info.transAxes)
        for i,mark in enumerate(fill):
            info.text(.4+.14*i,y, f"M{i+1}",va="center",ha="center",transform=info.transAxes,
                      color=TEAL if mark else "#7E8A94",
                      bbox=dict(boxstyle="round,pad=.25",facecolor="#DFEFEB" if mark else "#EFF1F3",edgecolor="none"))
    info.text(.04,.02,"One joint packet supplies four scores.",fontsize=6.4,transform=info.transAxes)
    data=load_source()
    risk_panel(b,data,"K562","c","Joint acquisition")
    b.text(.95,.93,"Pilot 0.2516   Always defer 0.2500",transform=b.transAxes,
           ha="right",va="top",fontsize=7)
    contrast_panel(c,data,"K562","d","Decision + floor minus comparator")
    queue = json.loads((DATA/"k562_review_risk_and_queue.json").read_text(encoding="utf-8"))
    c.axvspan(3.65,4.42,color="#F0F3F6",lw=0,zorder=0)
    c.set(xlim=(-.42,4.42),xticks=range(5),xticklabels=[4,8,16,32,"Mean"])
    for offset, ref in zip((-.21,0,.21), REFERENCES):
        row = next(r for r in queue["pairwise_same_draw"][0]["rows"]
                   if r["policy"]=="A6-ntc-floor" and r["comparator"]==ref
                   and r["budget"]=="mean_B4_to_32")
        color, marker, *_ = STYLES[ref]
        c.vlines(4+offset,*row["ci95"],color=color,lw=1)
        c.scatter(4+offset,row["delta"],color=color,marker=marker,s=9,zorder=4)
    schedules = [r for r in queue["mode2_queues"] if r["score"]=="SDI" and r["budget"]==32]
    title(path,"e","Same-floor policies can add controls in different rounds")
    for i, (policy, label, color) in enumerate([
        ("A6-ntc-floor", "A6 + floor", BLUE),
        ("A4-cov-ntc-floor", "A4-cov + floor", ORANGE),
    ]):
        r = next(r for r in schedules if r["policy"]==policy)
        rounds = np.arange(1,33)
        is_ntc = np.isin(rounds,r["ntc_rounds"])
        path.scatter(rounds, np.full(32,i), marker="s", s=10, color="#DCE2E7")
        path.scatter(rounds[is_ntc], np.full(is_ntc.sum(),i), marker="s", s=15, color=color)
    path.set(xticks=[1,4,8,16,24,32], yticks=[0,1], yticklabels=["Decision + floor","Precision + floor"],
             xlim=(.4,32.6),ylim=(1.65,-.65),xlabel="Acquisition round")
    path.spines["left"].set_visible(False)
    path.tick_params(axis="y",length=0)
    risk_labels = {FLOOR: "Decision + floor", SAME_FLOOR: "Precision + floor",
                   "A6": "Decision value", "A4-cov": "Covariance-aware precision",
                   "B0": "Pilot only", "Always defer": "Always defer", "Equal": "Equal allocation"}
    risk_handles = []
    for name in (*POLICIES, "B0", "Always defer"):
        properties = style(name)
        if name == "B0":
            properties.pop("marker")
        risk_handles.append(Line2D([], [], label=risk_labels[name], **properties))
    contrast_handles = [
        Line2D([], [], color=STYLES[name][0], marker=STYLES[name][1],
               linestyle="none", markersize=4, label=risk_labels[name])
        for name in REFERENCES
    ]
    for column, handles in enumerate((risk_handles, contrast_handles)):
        left, bottom, width, height = gs[2,column].get_position(fig).bounds
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(left+width/2, bottom+height/2),
                   ncol=2, fontsize=6.3, columnspacing=.9, handlelength=1.5, handletextpad=.45)
    export(fig,4,options)

if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir",type=Path)
    args=parser.parse_args()
    if args.alignment_dir:
        args.alignment_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                        "font.size":7.3,"axes.titlesize":7.7,"axes.spines.top":False,
                        "axes.spines.right":False,"axes.linewidth":.65,"pdf.fonttype":42,
                        "svg.fonttype":"none","legend.frameon":False,
                        "legend.fontsize":6.5,"savefig.facecolor":"white"})
    design(args)
    known_truth(args)
    k562(args)
