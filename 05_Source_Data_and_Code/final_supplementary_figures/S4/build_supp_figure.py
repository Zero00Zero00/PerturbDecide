"""Build the V7.3 donor-cost landscape, matched simulations, and exact weights."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import NullLocator
import numpy as np

HERE = Path(__file__).resolve().parent
STEM = "Supplementary_Figure_S4_V7.3"
WIDTH, HEIGHT = 180, 172
PACKAGE = Path("NC_Submission_Package_v1.8_20261128")
ARCHIVE = Path("PlanA_v1.7_Blind_Recheck_20261122")
CODE = PACKAGE / "05_Source_Data_and_Code"
GRID_CODE = CODE / "build_supplementary_figure_s4.py"
SUMMARY = CODE / "source_data/Supplementary_Figure_S4_simulation.json"
LEDGER = ARCHIVE / "03_Locked_Data_and_Ledgers/CD4_v1.8_V1Review_Round2_Supplements.json"
RECEIPT = ARCHIVE / "01_Current_v1.8_Reports/CD4_v1.8_V1Review_Round2_Supplements.md"
M, V, MARGIN, SMOOTH, DEFER = 400, .002410509491346195, .25, .15, .25
STOP = 2e-6
MEANS = (.07, .43, 121)
QUADRATURE = 20
SLICES = ((.005, .55), (.35, .50))
TRANSECT = 46
REGIMES = ("shared_control", "source_floor", "donor_heterogeneity")
USES = ("absolute", "ranking", "threshold")
INK, MUTED, HAIR = "#263844", "#4C5F69", "#DAE3E5"
SOURCE, NTC, DONOR, PAUSE = "#98CBBF", "#DCB27E", "#A296BE", "#E3E8EA"
FILLS = (SOURCE, "#A9C0CE", NTC, DONOR, PAUSE)
LABELS = ("Source cells", "Target cells", "Shared NTC", "Add donor", "Stop / defer")
TEAL, GOLD, PLUM = "#175F58", "#77501E", "#493865"
WIN, TIE, LOSE = "#215C57", "#D3DBDF", "#AB704D"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ndtr(x):
    x = np.asarray(x)
    y = np.fromiter((.5*math.erfc(-float(t)/math.sqrt(2)) for t in x.flat),
                    dtype=float, count=x.size)
    return y.reshape(x.shape)


def terminal_loss(mean, variance):
    sd = np.sqrt(SMOOTH**2 + variance)
    stay = ndtr((MARGIN-mean)/sd) - ndtr((-MARGIN-mean)/sd)
    return np.minimum.reduce((stay, 1-stay, np.full_like(stay, DEFER)))


def model_fields(shares, costs, control_share, source_share):
    """Exact reconstruction on the archived grid, with batched quadrature."""
    v_treat = V*(1-shares)*(1-control_share)
    drops = np.stack([source_share*v_treat/3, (1-source_share)*v_treat/3,
                      V*(1-shares)*control_share/21, V*shares/5], axis=1)
    nodes, weights = np.polynomial.hermite.hermgauss(QUADRATURE)
    weights /= np.sqrt(np.pi)
    mu = np.linspace(*MEANS)
    updated = mu[None,None,:,None] + np.sqrt(2*drops[:,:,None,None])*nodes
    after = terminal_loss(updated, V-drops[:,:,None,None]) @ weights
    gains = (terminal_loss(mu,V) - after).mean(axis=2)
    rates = np.broadcast_to(gains,(len(costs),len(shares),4)).copy()
    rates[:,:,:2] /= M
    rates[:,:,3] /= (M*costs[:,None])
    return rates, np.where(rates.max(axis=-1)<STOP,4,rates.argmax(axis=-1))


def baseline_func(raw):
    """Run the two archived functions in isolation without invoking the plot builder."""
    accepted = {"loss", "action_map"}
    tree = ast.parse(raw)
    archived = next(node for node in tree.body if isinstance(node, ast.Assign))
    require(ast.literal_eval(archived.value)==(M,V,MARGIN,SMOOTH,DEFER),
            "Archived model constants changed")
    fns = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in accepted]
    require({n.name for n in fns} == accepted, "Archived builder functions changed")
    namespace = dict(np=np, ndtr=ndtr, M=M, V=V, MARGIN=MARGIN,
                     SMOOTH=SMOOTH, DEFER=DEFER, STOP_GAIN=STOP)
    exec(compile(ast.Module(body=fns,type_ignores=[]),str(GRID_CODE),"exec"),namespace)
    return namespace["action_map"]


def assemble(root):
    paths = {"original_builder":GRID_CODE, "submission_plot_summary":SUMMARY,
             "paired_panel_ledger":LEDGER, "analysis_receipt":RECEIPT}
    raw = {key:(root/path).read_bytes() for key,path in paths.items()}
    manifest = {key:dict(path=path.as_posix(),sha256=sha(raw[key])) for key,path in paths.items()}
    with ZipFile(root/PACKAGE/"PerturbDecide_v1.8_Source_Data_and_Code.zip") as archive:
        for key in ("original_builder","submission_plot_summary"):
            require(archive.read(paths[key].relative_to(PACKAGE).as_posix())==raw[key],
                    f"{key} differs from the archived ZIP")
            manifest[key]["submission_zip_byte_match"] = True

    legacy = baseline_func(raw["original_builder"])
    shares=np.linspace(0,.9,61)
    costs=np.geomspace(.025,25,71)
    maps=[]
    for control,source in SLICES:
        _, winners=model_fields(shares,costs,control,source)
        np.testing.assert_array_equal(winners,legacy(shares,costs,control,source))
        require(not np.any(winners==1),"Target-cell dominance differs from the documented slices")
        maps.append(dict(control_share=control,source_treatment_share=source,winner=winners.tolist(),
                         action_counts=np.bincount(winners.ravel(),minlength=5).tolist()))
    require(maps[0]["action_counts"]==[1862,0,0,2065,404] and
            maps[1]["action_counts"]==[0,0,3974,357,0],"Original grid counts differ")
    require(maps[0]["winner"][TRANSECT]==[0]*44+[4]*5+[3]*12 and
            maps[1]["winner"][TRANSECT]==[2]*61,"Transect categories disagree")

    sim=json.loads(raw["submission_plot_summary"])
    audit=json.loads(raw["paired_panel_ledger"])["P0_05"]
    require(audit["E_read"] is False and audit["panels"]==180,"Unexpected simulation receipt")
    raw_panels=audit["per_panel"]
    check={(r["regime"],r["use"]):r["contrast"]["A6_vs_A4-cov"] for r in audit["cells"]}
    rows=[]
    for row in sim:
        key=(row["regime"],row["use"])
        saved=check[key]
        require(all(row[k]==saved[k] for k in saved),f"Summary mismatch for {key}")
        panels=[]
        for p in raw_panels:
            if (p["regime"],p["use"])==key:
                a4=p["strategies"]["A4-cov"]
                a6=p["strategies"]["A6"]
                require(a4["cost"]==a6["cost"]==audit["budget"],f"Unequal budget: {key}")
                panels.append(dict(panel=p["panel"],loss_A4_cov=a4["loss"],loss_A6=a6["loss"],
                                   paired_gain=a4["loss"]-a6["loss"]))
        require(len(panels)==20 and len({p["panel"] for p in panels})==20,f"Missing panel: {key}")
        vals=np.array([p["paired_gain"] for p in panels])
        np.testing.assert_allclose([vals.mean(), vals.std(ddof=1)/math.sqrt(20)],
                                   [row["paired_gain"],row["MCSE"]],rtol=0,atol=1e-15)
        tol=1e-12
        require([np.count_nonzero(q) for q in (vals>tol,np.abs(vals)<=tol,vals< -tol)]
                ==[row[k] for k in ("wins","ties","losses")],f"W/T/L disagrees for {key}")
        rows.append(dict(row,paired_panels=panels))
    require(len(rows)==9 and len(raw_panels)==180 and {(r["regime"],r["use"]) for r in rows}
            =={(a,b) for a in REGIMES for b in USES},"Regime grid changed")
    m=list(range(1,11))
    return dict(source_manifest=manifest, action_labels=LABELS, donor_shares=shares.tolist(),
                normalized_costs=costs.tolist(), maps=maps, transect_row=TRANSECT,
                model=dict(M=M,benchmark_variance=V,margin=MARGIN,smoothing=SMOOTH,defer_cost=DEFER,
                           stop_gain_per_cost=STOP,local_means=MEANS,quadrature_nodes=QUADRATURE),
                simulated=dict(budget=audit["budget"],seed=audit["seed"],tie_tolerance=1e-12,
                               ranking_implementation=audit["ranking_A6"],rows=rows),
                analytic=dict(targets=m, shared_equal_mean=[1]*10,
                              single_treatment_equal_mean=[1/n**2 for n in m],
                              shared_zero_sum=[0]*10))


def text(fig,x,y,label,size=8.,color=INK,**opts):
    return fig.text(x/WIDTH,y/HEIGHT,label,fontsize=size,color=color,va="center",**opts)


def heading(fig,x,y,letter,title):
    text(fig,x,y,letter,11.4,fontweight="bold")
    text(fig,x+6,y,title,10.4,fontweight="bold")


def axis(fig,x,y,w,h,label):
    ax=fig.add_axes([x/WIDTH,y/HEIGHT,w/WIDTH,h/HEIGHT],label=label)
    ax.tick_params(axis="both",length=2.7,width=.55,pad=2)
    return ax


def rule(fig,x1,y1,x2,y2,**opts):
    fig.add_artist(Line2D([x1/WIDTH,x2/WIDTH],[y1/HEIGHT,y2/HEIGHT],transform=fig.transFigure,**opts))


def bin_edges(centers):
    half=np.diff(centers)/2
    return np.r_[centers[0]-half[0],centers[:-1]+half,centers[-1]+half[-1]]


def runs(row):
    cuts=np.r_[0,np.flatnonzero(row[:-1]!=row[1:])+1,len(row)]
    return [(lo,hi,int(row[lo])) for lo,hi in zip(cuts[:-1],cuts[1:])]


def paint_regions(ax,grid,xedge,yedge):
    """Trace contiguous categories along their exact nearest-grid edges."""
    for action in np.unique(grid):
        spans=[(i,lo,hi) for i,row in enumerate(grid) for lo,hi,kind in runs(row)
               if kind==action]
        require([i for i,_,_ in spans]==list(range(spans[0][0],spans[-1][0]+1))
                and all(max(lo1,lo2)<min(hi1,hi2)
                        for (_,lo1,hi1),(_,lo2,hi2) in zip(spans[:-1],spans[1:])),
                "Disconnected action region; use a separate polygon per component")
        left=[(xedge[lo],yedge[j]) for i,lo,_ in spans for j in (i,i+1)]
        right=[(xedge[hi],yedge[j]) for i,_,hi in reversed(spans) for j in (i+1,i)]
        ax.add_patch(Polygon(left+right,facecolor=FILLS[action],edgecolor="none",zorder=1))
    boundary=[]
    for j,i in np.argwhere(grid[:,1:]!=grid[:,:-1]):
        boundary.append(((xedge[i+1],yedge[j]),(xedge[i+1],yedge[j+1])))
    for j,i in np.argwhere(grid[1:,:]!=grid[:-1,:]):
        boundary.append(((xedge[i],yedge[j+1]),(xedge[i+1],yedge[j+1])))
    ax.add_collection(LineCollection(boundary,color="#4C5666",linewidth=.55,alpha=.75,zorder=3))


def landscape(fig,data):
    heading(fig,4,166.2,"a","Which action has the highest gain per cost?")
    text(fig,4,160.5,"One-step population model · donor variance and cost vary; both within-lane shares are fixed in each map.",8,MUTED)
    shares=np.asarray(data["donor_shares"])
    cost=np.asarray(data["normalized_costs"])
    xe,ye=bin_edges(shares),bin_edges(cost)
    transect=data["transect_row"]
    axes=[]
    for i,(x,case) in enumerate(zip((14,99.5),data["maps"],strict=True)):
        grid=np.asarray(case["winner"])
        ax=axis(fig,x,91,76,60,f"a{i+1}")
        axes.append(ax)
        ax.set(yscale="log",xlim=(0,.9),ylim=(.025,25),
               xticks=[0,.3,.6,.9],xticklabels=["0","0.3","0.6","0.9"],
               yticks=[.05,.25,1,5,25],yticklabels=["0.05","0.25","1","5","25"])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="y",labelleft=i==0)
        if i==0:
            ax.set_ylabel("Normalized donor cost",fontsize=8.1,labelpad=3)
        paint_regions(ax,grid,xe,ye)
        for a in (.3,.6):
            ax.axvline(a,color="white",alpha=.45,lw=.6,zorder=2)
        for c in (.05,.25,1,5):
            ax.axhline(c,color="white",alpha=.45,lw=.6,zorder=2)
        mark=cost[transect]
        ax.axhline(mark,color="#3F5660",ls=(0,(3.4,2.1)),lw=.78,zorder=4)
        text(fig,x,154.6,
             f'NTC {100*case["control_share"]:g}%  ·  source-treatment {100*case["source_treatment_share"]:g}%',
             8.9,INK,fontweight="bold")
        labels=((.154,3.78,"Source cells",TEAL,11.2),(.775,.105,"Add donor",PLUM,10.5),
                (.78,8.8,"Stop / defer",MUTED,9.6)) if i==0 else (
                (.45,.68,"Shared NTC",GOLD,11.9),(.78,.039,"Add donor",PLUM,9.0))
        for xx,yy,name,color,size in labels:
            ax.text(xx,yy,name,color=color,fontsize=size,ha="center",va="center",
                    weight="bold",zorder=5)
        # The thin strips display the exact same sampled row as the dashed guides.
        for lo,hi,kind in runs(grid[transect]):
            left=max(0,xe[lo]); right=min(.9,xe[hi])
            fig.add_artist(Rectangle(((x+76*left/.9)/WIDTH,79.3/HEIGHT),
                                     76*(right-left)/(.9*WIDTH),2.25/HEIGHT,
                                     transform=fig.transFigure,fc=FILLS[kind],ec="none"))
        for lo,_,_ in runs(grid[transect])[1:]:
            xx=x+76*xe[lo]/.9
            rule(fig,xx,79.3,xx,81.55,color="#4C5666",lw=.55)
    text(fig,94.75,84.25,"Donor share of variance",8.4,ha="center")
    text(fig,14,75.9,"Matched cost 2.34 · source cells → stop / defer → add donor",7.5,INK)
    text(fig,99.5,75.9,"Matched cost 2.34 · shared NTC across the slice",7.5,INK)
    text(fig,14,71.8,"Stops below gain/cost of 2 × 10⁻⁶. No grid point selects target cells in these two slices.",
         7.5,MUTED)
    return axes


def simulations(fig,data):
    heading(fig,4,64.9,"b","When does decision-value allocation gain?")
    text(fig,4,59.6,"A4-cov − A6 (×10⁻³) · mean ± 1.96 MCSE · positive favors A6",7.9,MUTED)
    index={(r["regime"],r["use"]):r for r in data["simulated"]["rows"]}
    group_names=("Shared NTC","Source floor","Donor\nheterogeneity")
    xs=(26,56,86)
    y0, height, width = 16,36,25.5
    axes=[]
    for x,use,nice in zip(xs,USES,("Equivalence","Top-80 ranking","Threshold"),strict=True):
        ax=axis(fig,x,y0,width,height,"b-"+use)
        axes.append(ax)
        ax.set(xlim=(-3.1,12.35),ylim=(0,3),xticks=[0,5,10],yticks=[])
        ax.spines["left"].set_visible(False)
        ax.axvline(0,color="#87969C",lw=.62,ls=(0,(3,2)),zorder=1)
        text(fig,x+width/2,55.4,nice,8.0,INK,ha="center",fontweight="bold")
        for j,regime in enumerate(REGIMES):
            row=index[regime,use]
            center=2.5-j
            if j>0:
                ax.axhline(center+.5,color=HAIR,lw=.6)
            if x==xs[0]:
                text(fig,23,y0+height*(center+.10)/3,group_names[j],7.5,MUTED,ha="right",
                     linespacing=1.0)
            gain=row["paired_gain"]*1000
            half=row["MCSE"]*1960
            color=WIN if gain>0 else LOSE
            ax.errorbar(gain, center+.19, xerr=half, fmt="o" if gain>0 else "D",ms=3.9,
                        color=color,lw=1.12,capsize=2.25,zorder=4)
            left=.035
            count=[row[k] for k in ("wins","ties","losses")]
            color_seq=sum(([c]*n for c,n in zip((WIN,TIE,LOSE),count,strict=True)),[])
            for cell,color in enumerate(color_seq):
                i0=left+cell*.0465
                ax.add_patch(Rectangle((i0,center-.113),.041,.071,
                                       transform=ax.get_yaxis_transform(),fc=color,ec="none",zorder=3))
            focus=use=="ranking" and j>0
            ax.text(.50,center-.287," / ".join(map(str,count)),ha="center",va="center",
                    transform=ax.get_yaxis_transform(),fontsize=7.5,color=INK if focus else MUTED,
                    weight="bold" if focus else "normal",zorder=3)
    for i,(name,c) in enumerate(zip(("Win","Tie","Loss"),(WIN,TIE,LOSE),strict=True)):
        keyx=(26,40.5,53)[i]
        fig.add_artist(Rectangle((keyx/WIDTH,5.4/HEIGHT),2.15/WIDTH,1.65/HEIGHT,
                                 transform=fig.transFigure,fc=c,ec="none"))
        text(fig,keyx+3.0,6.2,name,7.5,MUTED)
    text(fig,67,6.2,"20 matched panels per cell",7.5,MUTED)
    return axes


def analytic(fig,data):
    heading(fig,119,64.9,"c","The geometry of the weights")
    text(fig,125,59.6,"Exact variance-drop multipliers",7.9,MUTED)
    ax=axis(fig,127,19.5,48.5,31.5,"c")
    a=data["analytic"]
    ax.set(xlim=(.78,10.30),ylim=(-.08,1.12),xticks=[1,3,5,7,10],yticks=[0,.5,1])
    ax.set_yticklabels(["0","0.5","1"])
    ax.yaxis.grid(True,color=HAIR,lw=.60,zorder=0)
    ax.set_axisbelow(True)
    ax.plot(a["targets"],a["shared_equal_mean"],color=GOLD,marker="D",lw=1.30,ms=3.5,zorder=3)
    ax.plot(a["targets"],a["single_treatment_equal_mean"],color=TEAL,marker="o",lw=1.45,
            ms=3.65,mfc="white",mew=.92,zorder=4)
    ax.plot(a["targets"],a["shared_zero_sum"],color=QUIET_BLUE,ls=(0,(3,2)),lw=1.05,zorder=1)
    ax.vlines(5,.04,1,color="#627480",lw=.75,ls=(0,(3,2)),zorder=2)
    ax.scatter([5,5],[1,.04],facecolors="white",edgecolors=[GOLD,TEAL],linewidths=1.0,s=29,zorder=5)
    ax.text(1.22,.865,"Shared NTC: 1",fontsize=7.6,color=GOLD)
    ax.text(5.45,.35,"One arm: 1/m²",fontsize=7.6,color=TEAL)
    ax.text(5.45,.14,"Zero-sum NTC: 0",fontsize=7.5,color=QUIET_BLUE)
    text(fig,151,11.1,"Number of targets (m)",7.8,ha="center")
    text(fig,124,5.6,"At m = 5",7.7,MUTED)
    text(fig,138,5.6,"1 ÷ 0.04 = 25×",10.0,TEAL,fontweight="bold")
    return ax


QUIET_BLUE="#4D6474"


def render(data,audit_scripts):
    plt.rcParams.update({
        "font.family":["Arial","DejaVu Sans"],"font.size":7.6,"pdf.fonttype":42,
        "svg.fonttype":"none","svg.hashsalt":STEM,"axes.spines.top":False,
        "axes.spines.right":False,"axes.linewidth":.68,"axes.edgecolor":MUTED,
        "xtick.color":MUTED,"ytick.color":MUTED,"savefig.facecolor":"white",
    })
    fig=plt.figure(figsize=(WIDTH/25.4,HEIGHT/25.4))
    a=landscape(fig,data)
    rule(fig,4,68.9,176,68.9,color=HAIR,lw=.75)
    rule(fig,115.6,4,115.6,65,color=HAIR,lw=.72)
    b=simulations(fig,data)
    c=analytic(fig,data)
    if audit_scripts:
        sys.path.insert(0,str(audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        axes=[*a,*b,c]
        require_matplotlib_panel_alignment(
            fig,axes=axes,panel_ids=[ax.get_label() for ax in axes],
            row_groups=[["a1","a2"],["b-absolute","b-ranking","b-threshold"]],
            json_out=HERE/f"{STEM}_alignment.json",strict=True,
        )
    fig.savefig(HERE/f"{STEM}.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(HERE/f"{STEM}.svg",metadata={"Date":None})
    fig.savefig(HERE/f"{STEM}.png",dpi=600)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-source",type=Path,metavar="PROJECT_ROOT")
    parser.add_argument("--audit-scripts",type=Path)
    args=parser.parse_args()
    path=HERE/"figure_source.json"
    if args.refresh_source:
        data=assemble(args.refresh_source)
        path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    else:
        data=json.loads(path.read_text(encoding="utf-8"))
    render(data,args.audit_scripts)


if __name__=="__main__":
    main()
