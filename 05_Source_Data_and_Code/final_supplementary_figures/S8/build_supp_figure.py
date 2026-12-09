"""Draw Supplementary Figure S8 from the two locked U2OS reference tables."""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
STEM = "Supplementary_Figure_S8_V7.3"
PACKAGE = Path("NC_Submission_Package_v1.8_20261128")
CODE = PACKAGE/"05_Source_Data_and_Code"
DATA = CODE/"source_data/C2_DRUGseq"
SI = PACKAGE/"03_Supplementary_Information/PerturbDecide_Supplementary_Information_v1.8.md"
DAYS = ("W2","W3")
REFS = ("within_primary_4tau","cross_day_9well_4tau")
MODULES = ("M1","M2","M3","M4")
CUTS = (.25,.75)
W,H = 180,178
INK, MUTED, HAIR = "#243744","#4E626D","#DCE6E8"
BLUE, TEAL, RUST, PLUM = "#2A5773","#286D63","#A14E2F","#67447A"
DIAG, NEUTRAL = "#83969E","#788B96"
ZONES = ((0.,.25,"Within","#E9F0F5","#BDD0E0"),
         (.25,.75,"Defer","#F4EEE2","#E5D3B2"),
         (.75,1.,"Outside","#E5F1EC","#B8D7CB"))
HERO = ("W3","QC-05-UB63_0.00318uM_24.0hr","M4")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def table(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")),delimiter="\t"))


def verify_close(a,b,message,tol=1e-12):
    require(math.isclose(a,b,rel_tol=0,abs_tol=tol),message)


def normal_cdf(x):
    return .5*math.erfc(-x/math.sqrt(2))


def archived_q(contrast,se,tau,prior_multiplier):
    """Frozen normal-reference transform, for validation of archived q only."""
    v=se**2
    prior=(prior_multiplier*tau)**2
    shrink=prior/(prior+v)
    m,sd=shrink*contrast,math.sqrt(shrink*v)
    return normal_cdf((-tau-m)/sd)+normal_cdf((m-tau)/sd)


def assemble(root):
    paths={"frozen_config":DATA/"config_frozen.json","diagnostics":DATA/"v3_diagnostics.json",
           "manifest":DATA/"panel_manifest.tsv","archived_analysis":CODE/"run_c2_g2_g3.py",
           "supporting_information":SI}
    paths.update({f"{day}_{tag}":DATA/f"{day.lower()}_{file}"
                  for day in DAYS for tag,file in (("tasks","reference_tasks.tsv"),("summary","summary.json"))})
    raw={key:(root/p).read_bytes() for key,p in paths.items()}
    provenance={k:dict(path=p.as_posix(),sha256=sha(raw[k])) for k,p in paths.items()}
    with ZipFile(root/PACKAGE/"PerturbDecide_v1.8_Source_Data_and_Code.zip") as zip_source:
        for key in paths.keys()-{"supporting_information"}:
            name=paths[key].relative_to(PACKAGE).as_posix()
            require(zip_source.read(name)==raw[key],f"Expanded file differs from submitted ZIP: {name}")
            provenance[key]["submission_zip_byte_match"]=True
    cfg=json.loads(raw["frozen_config"])
    require((cfg["n_conditions"],cfg["n_modules"],cfg["defer_cost"],cfg["reference_prior_sd_multiplier"])
            ==(24,4,.25,4.) and cfg["terminal_tie"]==["within","outside","defer"]
            and cfg["cross_day_full_plate_reference"],"Frozen reference or decision rule differs")
    locked_code=ast.parse(raw["archived_analysis"])
    action=next(n for n in locked_code.body if isinstance(n,ast.FunctionDef) and n.name=="best_action")
    ns={"np":np}
    exec(compile(ast.Module(body=[action],type_ignores=[]),str(paths["archived_analysis"]),"exec"),ns)
    rule=ns["best_action"]
    require([rule(q) for q in (0,.25,.5,.75,1)]==["within","within","defer","outside","outside"],
            "Archived action boundaries or tie order differ")
    require("abs(abs(t) - taus[i % 4]) <= se" in raw["archived_analysis"].decode("utf-8-sig"),
            "Near-threshold selection no longer matches the archived inclusive rule")
    roster=table(raw["manifest"])
    require(len(roster)==24 and len({r["Sample"] for r in roster})==24,"Condition roster differs")
    identities={(r["Sample"],module) for r in roster for module in MODULES}
    diagnostics=json.loads(raw["diagnostics"])
    output={}
    for day in DAYS:
        rows=table(raw[f"{day}_tasks"])
        keyed={(r["reference"],r["condition"],r["module"]):r for r in rows}
        require(len(rows)==len(keyed)==192 and set(keyed)=={(ref,*k) for ref in REFS for k in identities},
                f"References have missing or duplicated tasks: {day}")
        summary=json.loads(raw[f"{day}_summary"])
        pairs=[]
        for condition,module in sorted(identities):
            members=[]
            for ref in REFS:
                raw_row=keyed[ref,condition,module]
                require(raw_row["day"]==day,f"Day label mismatch: {condition}/{module}")
                r={k:float(raw_row[k]) for k in ("contrast","se","threshold","q")}
                require(all(math.isfinite(v) for v in r.values()) and r["se"]>0
                        and r["threshold"]>0 and 0<=r["q"]<=1,"Invalid reference coordinates")
                verify_close(r["threshold"],summary["taus"][MODULES.index(module)],"Evaluated-day threshold differs")
                verify_close(archived_q(r["contrast"],r["se"],r["threshold"],cfg["reference_prior_sd_multiplier"]),
                             r["q"],f"Archived reference probability mismatch: {day}/{condition}/{module}")
                r["action"]=rule(r["q"])
                members.append(r)
            same,other=members
            verify_close(same["threshold"],other["threshold"],"Compared references use different thresholds")
            pairs.append(dict(condition=condition,module=module,same=same,other=other,
                              near=abs(abs(same["contrast"])-same["threshold"])<=same["se"],
                              agreement=same["action"]==other["action"]))
        near=sorted((r for r in pairs if r["near"]),
                    key=lambda r:(r["same"]["q"],r["condition"],r["module"]))
        for position,r in enumerate(near,1):
            r["near_index"]=position
        same=np.array([[r["same"][k] for k in ("contrast","se","q")] for r in pairs])
        other=np.array([[r["other"][k] for k in ("contrast","se","q")] for r in pairs])
        absolute_delta_q=[abs(r["same"]["q"]-r["other"]["q"]) for r in near]
        agree=sum(r["agreement"] for r in near)
        metrics=dict(n_all=len(pairs),n_near=len(near),agree=agree,
                     disagree=len(near)-agree,pearson_r=float(np.corrcoef(same[:,0],other[:,0])[0,1]),
                     median_abs_raw_delta=float(np.median(np.abs(same[:,0]-other[:,0]))),
                     median_abs_delta_q=float(np.median(absolute_delta_q)),
                     mean_se_same=float(np.mean(same[:,1])),mean_se_other=float(np.mean(other[:,1])))
        d=diagnostics[day.lower()]["reference_diagnostics"]
        r=summary["ref_diagnostics"]
        for label,value in (("within_vs_cross_theta_corr",metrics["pearson_r"]),
                            ("within_R_mean_SE",metrics["mean_se_same"]),
                            ("cross_9well_R_mean_SE",metrics["mean_se_other"]),
                            ("within_R_near_tau_frac",len(near)/len(pairs))):
            verify_close(value,r[label],f"{day} {label} differs from summary")
        for label,value in (("near_threshold_n",metrics["n_near"]),
                            ("near_threshold_reference_action_agree",metrics["agree"]),
                            ("near_threshold_median_abs_q_difference",metrics["median_abs_delta_q"]),
                            ("median_abs_contrast_difference",metrics["median_abs_raw_delta"])):
            verify_close(value,d[label],f"{day} {label} differs from archived diagnostic")
        output[day]=dict(metrics=metrics,rows=pairs)
    require([(output[d]["metrics"]["n_near"],output[d]["metrics"]["agree"]) for d in DAYS]
            ==[(10,4),(20,5)],"S20 agreement counts changed")
    require([round(output[d]["metrics"]["pearson_r"],4) for d in DAYS]==[.9956,.9942],
            "S20 correlations changed")
    featured=[r for r in output["W3"]["rows"] if r["near"] and
              {r["same"]["action"],r["other"]["action"]}=={"within","outside"}]
    require(len(featured)==1 and
            (featured[0]["condition"],featured[0]["module"],featured[0]["near_index"])
            ==(HERO[1],HERO[2],19),"Featured task does not match the sole double crossing in W3")
    require("0.9956 (W2) and 0.9942 (W3)" in raw["supporting_information"].decode("utf-8-sig"),
            "The S20 evidence paragraph changed")
    return dict(source_manifest=provenance,days=output,reference_names=REFS,
                rule=dict(loss_order=["within","outside","defer"],boundary_q=[.25,.75],
                          defer_cost=.25,threshold_selection="abs(abs(contrast_same)-tau)<=SE_same"),
                featured=dict(day=HERO[0],condition=HERO[1],module=HERO[2],near_index=19))


def txt(fig,x,y,label,size=8,color=INK,**opts):
    return fig.text(x/W,y/H,label,fontsize=size,color=color,va="center",**opts)


def rule(fig,x1,y1,x2,y2,**opts):
    fig.add_artist(Line2D([x1/W,x2/W],[y1/H,y2/H],transform=fig.transFigure,**opts))


def heading(fig,x,y,letter,title):
    txt(fig,x,y,letter,11.4,fontweight="bold")
    txt(fig,x+5.8,y,title,10.2,fontweight="bold")


def axis(fig,x,y,w,h,label):
    ax=fig.add_axes([x/W,y/H,w/W,h/H],label=label)
    ax.tick_params(axis="both",length=2.55,width=.63,pad=2.5)
    return ax


def identity_plot(fig,day,data,x,letter):
    rows=data["rows"]
    heading(fig,x-9,157.0,letter,day)
    ax=axis(fig,x,107.0,45,45,f"{letter}-identity")
    low,high=-.90,3.90
    ax.set(xlim=(low,high),ylim=(low,high),xticks=[0,1,2,3],yticks=[0,1,2,3])
    ax.set_aspect("equal",adjustable="box")
    ax.set_facecolor("#F6F8F9")
    ax.set_axisbelow(True)
    ax.grid(color="#E3EAED",lw=.52)
    ax.plot([low,high],[low,high],color=DIAG,lw=.85,ls=(0,(3,2.1)),zorder=2)
    for featured in (False,True):
        group=[r for r in rows if r["near"] is featured]
        points=[(r["same"]["contrast"],r["other"]["contrast"]) for r in group]
        require(all(low<x<high and low<y<high for x,y in points),"Reference point outside common axes")
        xx,yy=zip(*points)
        ax.scatter(xx,yy,s=28 if featured else 17,facecolors="white" if featured else BLUE,
                   edgecolors=RUST if featured else "none",alpha=.96 if featured else .48,
                   linewidths=1.0 if featured else 0,zorder=4 if featured else 3)
    if day=="W3":
        anchor=next(r for r in rows if (r["condition"],r["module"])==HERO[1:])
        coords=(anchor["same"]["contrast"],anchor["other"]["contrast"])
        ax.scatter(*coords,s=73,fc="none",ec=PLUM,lw=1.15,zorder=5)
        ax.annotate("",coords,xytext=(1.08,-.37),textcoords="data",
                    arrowprops=dict(arrowstyle="-",color=PLUM,lw=.7,shrinkA=0,shrinkB=5))
        ax.text(1.21,-.37,"19",fontsize=8.1,color=PLUM,ha="left",va="center",fontweight="bold")
    metric=data["metrics"]
    tx=x+48.5
    txt(fig,tx,145.0,f'{metric["pearson_r"]:.4f}',13.7,BLUE,fontweight="bold")
    txt(fig,tx,139.6,"Pearson r · raw effects",7.75,MUTED)
    txt(fig,tx,130.5,"96 tasks",8.1,INK,fontweight="bold")
    txt(fig,tx,124.6,f'{metric["n_near"]} near the',7.6,RUST)
    txt(fig,tx,120.7,"effect threshold",7.6,RUST)
    txt(fig,tx,111.2,f'{metric["median_abs_raw_delta"]:.4f}',9.2,INK,fontweight="bold")
    txt(fig,tx,106.0,"Median |Δ contrast|",7.45,MUTED)
    return ax


def platform(ax):
    """Probability-zone bands; facet depth is decorative and fixed in size."""
    depth=1/(ax.get_position().height*H)
    face=1+.22*depth
    for lo,hi,label,pale,lip in ZONES:
        ax.axvspan(lo,hi,facecolor=pale,edgecolor="none",zorder=0)
        ax.add_patch(Rectangle((lo,face),hi-lo,.68*depth,transform=ax.get_xaxis_transform(),
                               clip_on=False,facecolor=lip,edgecolor="none",zorder=5))
        ax.text((lo+hi)/2,1+2.75*depth,label,ha="center",va="center",fontsize=8.0,
                color=INK,transform=ax.get_xaxis_transform())
    for boundary in CUTS:
        ax.axvline(boundary,color="#6D7880",lw=.79,zorder=1)
    # End facets are kept outside the data area and do not encode probability.
    for x,z in ((0,ZONES[0]),(1,ZONES[-1])):
        step=.010 if x==1 else -.010
        corners=((x,face),(x+step,face+.35*depth),
                 (x+step,face+1.03*depth),(x,face+.68*depth))
        ax.add_patch(Polygon(corners,transform=ax.get_xaxis_transform(),clip_on=False,
                             fc=z[4],ec="none",alpha=.70,zorder=5))


def probability_rails(fig,day,group,x,y,height,letter):
    rows=sorted((r for r in group["rows"] if r["near"]),key=lambda r:r["near_index"])
    heading(fig,x-10,82.2,letter,f"{day}  ·  reference-derived calls")
    ax=axis(fig,x,y,69,height,f"{letter}-probability")
    ax.set(xlim=(-.011,1.011),ylim=(len(rows)-.52,-.52),
           xticks=[0,.25,.50,.75,1],xticklabels=["0","0.25","0.50","0.75","1"],yticks=[])
    ax.spines["left"].set_visible(False)
    platform(ax)
    for i,r in enumerate(rows):
        focus=(day,r["condition"],r["module"])==HERO
        switched=not r["agreement"]
        same,other=(r[k]["q"] for k in ("same","other"))
        col=PLUM if focus else RUST if switched else NEUTRAL
        if focus:
            ax.axhspan(i-.40,i+.41,color="#EFE7F5",alpha=.95,zorder=.5)
        elif i%2==1:
            ax.axhline(i+.47,color="white",alpha=.78,lw=.50,zorder=.4)
        rowlabel=f'{r["near_index"]:02d}'
        ax.text(-.026,i,rowlabel,transform=ax.get_yaxis_transform(),ha="right",va="center",
                fontsize=7.5,color=PLUM if focus else MUTED,fontweight="bold" if focus else "normal")
        ax.plot([same,other],[i-.11,i+.11],color=col,
                lw=1.62 if focus else 1.10 if switched else .76,zorder=2.5 if focus else 2)
        for limit in CUTS:
            if switched and min(same,other)<limit<max(same,other):
                ycross=i-.11+.22*(limit-same)/(other-same)
                ax.scatter(limit,ycross,s=13 if focus else 8,marker="o",fc="white",
                           ec=col,lw=.74 if focus else .55,zorder=3)
        ax.scatter(same,i-.11,s=21 if focus else 18,marker="o",fc="white",ec=col,lw=.91,zorder=4)
        ax.scatter(other,i+.11,s=24 if focus else 20,marker="D",fc=col,ec="white",lw=.44,zorder=4.1)
    return ax


def summary(fig,data):
    heading(fig,4.5,32.4,"e","Call agreement near the threshold")
    txt(fig,4.5,26.7,"Same call",7.6,MUTED)
    txt(fig,50.0,26.7,"Median |Δq|",7.6,MUTED,ha="center")
    txt(fig,74.8,26.7,"Mean SE · all 96",7.6,MUTED,ha="center")
    for day,cy in zip(DAYS,(21.75,11.82),strict=True):
        m=data["days"][day]["metrics"]
        txt(fig,4.5,cy,f'{day}   {m["agree"]}/{m["n_near"]}',9,INK,fontweight="bold")
        for i in range(m["n_near"]):
            x=4.7+i*1.62
            fig.add_artist(Rectangle((x/W,(cy-4.32)/H),1.28/W,1.66/H,
                                     transform=fig.transFigure,
                                     fc=NEUTRAL if i<m["agree"] else RUST,ec="none"))
        txt(fig,50.0,cy,f'{m["median_abs_delta_q"]:.3f}',8.65,INK,ha="center",fontweight="bold")
        txt(fig,74.8,cy,f'{m["mean_se_same"]:.4f} → {m["mean_se_other"]:.4f}',
            7.55,INK,ha="center")
    featured=data["featured"]
    row=next(r for r in data["days"][featured["day"]]["rows"]
             if (r["condition"],r["module"])==(featured["condition"],featured["module"]))
    q0,q1=(row[key]["q"] for key in ("same","other"))
    txt(fig,4.5,3.45,f'W3 task 19  ·  {q0:.3f} → {q1:.3f}  ·  outside → within',
        7.55,PLUM,fontweight="bold")


def render(data,audit_scripts):
    plt.rcParams.update({
        "font.family":["Arial","DejaVu Sans"],"font.size":7.7,"axes.spines.top":False,
        "axes.spines.right":False,"axes.linewidth":.68,"axes.edgecolor":MUTED,
        "xtick.color":MUTED,"ytick.color":MUTED,"pdf.fonttype":42,
        "svg.fonttype":"none","svg.hashsalt":STEM,"savefig.facecolor":"white",
    })
    fig=plt.figure(figsize=(W/25.4,H/25.4))
    txt(fig,4.5,171.3,"Effects are highly correlated. Calls diverge near thresholds.",14.85,INK,fontweight="bold")
    txt(fig,4.5,164.4,"U2OS whole-well replays · swapping the reference changes both plate observations and precision",8.2,MUTED)
    a=identity_plot(fig,"W2",data["days"]["W2"],14.5,"a")
    b=identity_plot(fig,"W3",data["days"]["W3"],104.0,"b")
    txt(fig,4.48,129.5,"Other-day raw contrast",7.8,INK,rotation=90,rotation_mode="anchor",ha="center")
    txt(fig,81.8,101.5,"Same-day raw contrast",8.0,INK,ha="center")
    rule(fig,4.5,98.0,175.2,98.0,color=HAIR,lw=.72)
    txt(fig,4.5,94.2,"From effect threshold to action boundaries",10.55,INK,fontweight="bold")
    txt(fig,4.5,90.0,"Outlined tasks: ||same-day contrast| − threshold| ≤ same-day SE",7.6,MUTED)
    txt(fig,4.5,86.2,"Rows ordered by same-day probability within each day.",7.55,MUTED)
    legend=[
        Line2D([],[],ls="",marker="o",ms=4.75,mfc="white",mec=MUTED,label="Same day"),
        Line2D([],[],ls="",marker="D",ms=4.75,mfc=MUTED,mec="white",label="Other day"),
        Line2D([],[],lw=1.30,color=RUST,label="Different call"),
    ]
    fig.legend(handles=legend,loc="center right",bbox_to_anchor=(174/W,88.2/H),ncol=3,
               fontsize=7.6,frameon=False,borderaxespad=0,handlelength=1.1,
               handletextpad=.35,columnspacing=1.1)
    c=probability_rails(fig,"W2",data["days"]["W2"],14.5,42.2,31.65,"c")
    d=probability_rails(fig,"W3",data["days"]["W3"],104.0,10.5,63.35,"d")
    rule(fig,4.5,37.0,86.8,37.0,color=HAIR,lw=.70)
    summary(fig,data)
    txt(fig,138.5,3.0,"Reference outside probability",7.9,INK,ha="center")
    fig.canvas.draw()
    c_box,d_box=(ax.get_position() for ax in (c,d))
    require(abs(c_box.width-d_box.width)<1e-8 and abs(c_box.y1-d_box.y1)<1e-8
            and abs(c_box.height/10-d_box.height/20)*H<.01,
            "Probability rails should share a horizontal scale, top edge and row pitch")
    if audit_scripts:
        sys.path.insert(0,str(audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig,axes=[a,b,c,d],panel_ids=[ax.get_label() for ax in (a,b,c,d)],
            row_groups=[["a-identity","b-identity"]],
            column_groups=[["a-identity","c-probability"],["b-identity","d-probability"]],
            exemptions=[
                {"panels":["c-probability"],"checks":["column"],"reason":"The probability tracks share their own larger scale."},
                {"panels":["d-probability"],"checks":["column"],"reason":"The probability tracks share their own larger scale."},
            ],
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
    opts=parser.parse_args()
    out=HERE/"figure_source.json"
    if opts.refresh_source:
        data=assemble(opts.refresh_source)
        out.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    else:
        data=json.loads(out.read_text(encoding="utf-8"))
    render(data,opts.audit_scripts)


if __name__=="__main__":
    main()
