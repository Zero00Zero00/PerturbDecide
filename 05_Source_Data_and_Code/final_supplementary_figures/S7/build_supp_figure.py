"""Render S7 V7.3 from the original factorials and locked replay derivatives."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
STEM = "Supplementary_Figure_S7_V7.3"
W, H = 180, 248
P = Path("NC_Submission_Package_v1.8_20261128")
CODE = P/"05_Source_Data_and_Code"
R7 = CODE/"source_data/R7"
SI = P/"03_Supplementary_Information/PerturbDecide_Supplementary_Information_v1.8.md"
BUDGETS = (4,8,16,32)
SCREENS = ("K562","RPE1","HepG2")
CELLS = ("00","01","10","11")
TIES = ("roster","variance")
FIELDS = ("estimate","lo","hi")
INK, MUTED, HAIR = "#253642", "#4D606B", "#D8E2E5"
BLUE, OCHRE, PLUM, TEAL = "#285B78", "#9A512C", "#5D467A", "#397B74"
ROW_FILLS = ("#EAF2F6", "#F6EBE5")
ROW_EDGES = ("#B9CFDB", "#DEC7B7")
SHADOWS = ("#D7E6EE", "#E8D8CE")
COORDS = (-44,26)


def require(test,message):
    if not test:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def decode(raw):
    return raw.decode("utf-8-sig")


def table(raw, delimiter=","):
    return list(csv.DictReader(io.StringIO(decode(raw)),delimiter=delimiter))


def check_value(a,b,name):
    require(math.isclose(a,b,abs_tol=1e-12,rel_tol=0),f"Closure mismatch: {name}")


def printed_rows(si,number):
    block=si.split(f"## Supplementary Table S{number} |",1)[1].split("\n## ",1)[0]
    return [[x.strip() for x in line.strip("|").split("|")]
            for line in block.splitlines() if line.startswith(tuple(f"| {s}" for s in SCREENS))]


def display_numbers(cell):
    return [float(v.replace("−","-")) for v in re.findall(r"[−+-]?\d+\.\d+",cell)]


def classification(before,after,change):
    if before["estimate"]<0<after["estimate"]:
        return "negative_to_positive", before["hi"]<0<after["lo"] and change["lo"]>0
    if after["estimate"]<0<before["estimate"]:
        return "positive_to_negative", after["hi"]<0<before["lo"] and change["hi"]<0
    return "no_strict_reversal",False


def assemble(root):
    paths={"protocol":CODE/"r7_protocol.json","ledger":R7/"r7_scenario_ledger.csv",
           "contrasts":R7/"r7_all_contrasts.csv","rounds":R7/"r7_round_summary.csv",
           "fixed_paths":R7/"r9_fixed_path_cross_scoring.csv","R7_summary":R7/"r7_summary.json",
           "main_factorials":CODE/"source_data/Main_Figures/Fig05_V5.2_factorial.tsv",
           "original_builder":CODE/"build_r10_figure_s7.py",
           "fixed_path_code":CODE/"r9_fixed_path_summary.py","supporting_text":SI}
    raw={key:(root/path).read_bytes() for key,path in paths.items()}
    manifest={key:dict(path=path.as_posix(),sha256=sha(raw[key])) for key,path in paths.items()}
    with ZipFile(root/P/"PerturbDecide_v1.8_Source_Data_and_Code.zip") as archived:
        for key in paths.keys()-{"supporting_text"}:
            require(archived.read(paths[key].relative_to(P).as_posix())==raw[key],
                    f"Expanded source differs from ZIP: {key}")
            manifest[key]["submission_zip_byte_match"]=True
    lock=json.loads(raw["protocol"])
    receipt=json.loads(raw["R7_summary"])
    require(receipt["protocol_sha256"]==sha(raw["protocol"]) and
            lock["budgets"]==[0,*BUDGETS] and lock["draws"]==399,"R7 scope changed")
    expected={(s,"original","") for s in SCREENS}
    expected |= {(s,k,str(seed)) for s in SCREENS for k in ("queue","split")
                 for seed in lock[f"{k}_seeds"]}
    ledger_rows=table(raw["ledger"])
    ledger={(r["screen"],r["kind"],r["seed"]):r for r in ledger_rows}
    require(len(ledger_rows)==len(ledger)==45 and set(ledger)==expected,"R7 scenarios changed")
    round_rows=table(raw["rounds"])
    require(len(round_rows)==360 and all(int(r["different_choice_tie_rules"])==0 for r in round_rows),
            "R7 path tie-rule comparison differs")
    round_keys=Counter((r["screen"],r["kind"],r["seed"]) for r in round_rows)
    require(set(round_keys)==expected and set(round_keys.values())=={8},"Missing path comparison")
    replay_rows=table(raw["contrasts"])
    replay={(r["screen"],r["kind"],r["seed"],r["measure"],r["budget"]):r for r in replay_rows}
    require(len(replay)==len(replay_rows),"Duplicate contrast entries")
    fixed_rows=table(raw["fixed_paths"])
    fixed={(r["screen"],r["kind"],r["seed"]):r for r in fixed_rows}
    require(len(fixed_rows)==len(fixed)==42 and set(fixed)=={k for k in expected if k[1]!="original"},
            "Fixed-path option grid disagrees with protocol")
    factorial={(r["screen"],r["code"]):r for r in table(raw["main_factorials"],"\t")}
    require(set(factorial)=={(s,c) for s in SCREENS for c in CELLS},"Main figure has missing cells")

    runs=[]
    for case in sorted(expected,key=lambda k:(SCREENS.index(k[0]),("original","queue","split").index(k[1]),k[2])):
        s,kind,seed=case
        row=ledger[case]
        n_tasks,n_draws=(int(row[k]) for k in ("verified_tasks","valid_draws"))
        require(row["status"]=="complete" and n_draws==399 and n_tasks>=lock["min_tasks"],
                f"Non-evaluable run requires explicit graphics: {case}")
        both={}
        for tie in TIES:
            names={f"D{c}":f"D_{tie}_{c}" for c in CELLS}
            names.update(delta0=f"terminal_at_0_{tie}",delta1=f"terminal_at_1_{tie}",
                         interaction=f"scale_interaction_{tie}")
            both[tie]={}
            for key,name in names.items():
                r=replay[(*case,name,"mean")]
                require((int(r["n_tasks"]),int(r["n_draws"]))==(n_tasks,n_draws),
                        f"Contrast denominator disagrees: {case}/{name}")
                vals={v:float(r[v]) for v in FIELDS}
                require(vals["lo"]<=vals["hi"],f"Reverse interval {case}/{name}")
                budgets=[replay[(*case,name,str(b))] for b in BUDGETS]
                check_value(math.fsum(float(x["estimate"]) for x in budgets)/4,vals["estimate"],(case,name))
                if key.startswith("D"):
                    check_value(float(row[name]),vals["estimate"],(case,name,"ledger"))
                if kind!="original" and key!="interaction":
                    column=key if key.startswith("D") else f"terminal_at_{key[-1]}"
                    other=fixed[case]
                    require(all(vals[k]==float(other[f"{column}_{k}"]) for k in FIELDS),
                            f"Fixed-path summary mismatch {case}/{column}")
                    require((int(other["verified_tasks"]),int(other["valid_draws"]))==(n_tasks,n_draws),
                            f"Fixed-path support mismatch {case}")
                both[tie][key]=vals
        require(both["roster"]==both["variance"],f"Tie-rule estimate or interval changed: {case}")
        d=both["roster"]
        flags={}
        for i in (0,1):
            before,after=d[f"D{i}0"],d[f"D{i}1"]
            change=d[f"delta{i}"]
            check_value(after["estimate"]-before["estimate"],change["estimate"],(case,i,"Δ"))
            pattern,supported=classification(before,after,change)
            flags[str(i)]=dict(pattern=pattern,supported=supported)
            if kind!="original":
                require((pattern,supported)==(fixed[case][f"path_{i}_reversal"],
                         fixed[case][f"path_{i}_interval_support"]=="True"),
                        f"Archived reversal classification mismatch: {case}/{i}")
        check_value(d["delta1"]["estimate"]-d["delta0"]["estimate"],d["interaction"]["estimate"],(case,"I"))
        if kind=="original":
            for c in CELLS:
                require(all(d[f"D{c}"][k]==float(factorial[s,c][k]) for k in FIELDS),
                        f"Main Fig. 5d source mismatch: {s}/{c}")
        runs.append(dict(screen=s,kind=kind,seed=seed,status=row["status"],
                         n_tasks=n_tasks,n_draws=n_draws,ties=both,sign_switches=flags))

    si=decode(raw["supporting_text"])
    printed16={r[0]:r[1:] for r in printed_rows(si,16)}
    printed17={r[0]:r[1:] for r in printed_rows(si,17)}
    for r in (v for v in runs if v["kind"]=="original"):
        s,d=r["screen"],r["ties"]["roster"]
        for c,q in zip(CELLS,printed16[s],strict=True):
            require([round(d[f"D{c}"][k],4) for k in FIELDS]==display_numbers(q),
                    f"Table S16 differs {s}/{c}")
        require([round(d["interaction"][k],4) for k in FIELDS]==display_numbers(printed17[s][-1]),
                f"Table S17 interaction differs {s}")
    printed19={(r[0].split(",")[0], "queue" if "queues" in r[0] else "split"):r[1:]
               for r in printed_rows(si,19)}
    summary=[]
    for s in SCREENS:
        for kind in ("queue","split"):
            relevant=[r for r in runs if (r["screen"],r["kind"])==(s,kind)]
            p=printed19[s,kind]
            require(int(p[0])==len(relevant),"Table S19 denominator differs")
            row=dict(screen=s,kind=kind,n=len(relevant),paths={})
            for i in (0,1):
                x=[r["ties"]["roster"][f"delta{i}"]["estimate"] for r in relevant]
                flags=[r["sign_switches"][str(i)] for r in relevant]
                patterns=Counter(f["pattern"] for f in flags)
                supported=Counter(f["pattern"] for f in flags if f["supported"])
                for direction,arrow in (("negative_to_positive","↑"),("positive_to_negative","↓")):
                    n=re.search(r"(\d+)\s*"+arrow,p[i+1])
                    require((int(n.group(1)) if n else 0)==patterns[direction],
                            f"Table S19 switch counts disagree: {s}/{kind}/{i}")
                triple=[median(x),min(x),max(x)]
                require([round(v,4) for v in triple]==display_numbers(p[i+1]),
                        f"Table S19 median/range differ: {s}/{kind}/{i}")
                row["paths"][str(i)]=dict(median_min_max=triple,patterns=dict(patterns),supported=dict(supported))
            summary.append(row)
    return dict(source_manifest=manifest,runs=runs,repeat_summary=summary,averaged_budgets=BUDGETS,
                original_scales={s:lock["screens"][s]["scale"] for s in SCREENS},
                n_draws=399, paired_interval="nominal within-run 95% paired reference percentile")


def txt(fig,x,y,label,size=8,color=INK,**opts):
    return fig.text(x/W,y/H,label,fontsize=size,color=color,va="center",**opts)


def rule(fig,x1,y1,x2,y2,**opts):
    fig.add_artist(Line2D([x1/W,x2/W],[y1/H,y2/H],transform=fig.transFigure,**opts))


def axis(fig,x,y,w,h,name):
    a=fig.add_axes([x/W,y/H,w/W,h/H],label=name)
    a.tick_params(length=2.55,width=.6,pad=2.2)
    return a


def headline(fig,x,y,letter,screen):
    txt(fig,x,y,letter,10.9,fontweight="bold")
    txt(fig,x+5.8,y,screen,10.2,fontweight="bold")


def fmt(x):
    return f"{x*1000:+.2f}".replace("-","−")


def fmt_interval(q):
    return f'[{fmt(q["lo"])}, {fmt(q["hi"])}]'


def pair_values(run):
    d=run["ties"]["roster"]
    return (d["delta0"]["estimate"]*1000,d["delta1"]["estimate"]*1000)


def facet(ax,x,y,w,h,path):
    """Shallow node faceting groups levels. Positions of nodes are categorical."""
    main=Rectangle((x,y),w,h,facecolor=ROW_FILLS[path],
                   edgecolor=ROW_EDGES[path],linewidth=.62,zorder=2)
    # The edge is fixed in physical size and carries no quantitative encoding.
    depth=(1.15,-1.0)
    side=[(x+w,y),(x+w+depth[0],y+depth[1]),(x+w+depth[0],y+h+depth[1]),(x+w,y+h)]
    foot=[(x,y),(x+depth[0],y+depth[1]),(x+w+depth[0],y+depth[1]),(x+w,y)]
    for shape in (side,foot):
        ax.add_patch(Polygon(shape,fc=SHADOWS[path],ec="none",zorder=1))
    ax.add_patch(main)


def factorial(fig,run,x,letter):
    headline(fig,x,226.2,letter,run["screen"])
    a=axis(fig,x,177.7,52.4,44.2,f"{letter}-factorial")
    a.set(xlim=(0,52.4),ylim=(0,44.2))
    a.set_axis_off()
    centers=(11.6,40.1)
    for i,xc in enumerate(centers):
        a.text(xc,43.2,f"Terminal {i}",ha="center",va="center",fontsize=7.5,color=MUTED)
        a.plot([xc,xc],[19.5,28.0],color="#8B9BA6",ls=(0,(2.3,2.4)),lw=.78,zorder=0)
    d=run["ties"]["roster"]
    for i,cy in enumerate((34.3,14.25)):
        for j,xc in enumerate(centers):
            code=f"D{i}{j}"
            v=d[code]
            facet(a,xc-10.9,cy-5.9,21.8,11.8,i)
            a.text(xc,cy+1.69,f'{code}  {fmt(v["estimate"])}',ha="center",va="center",
                   fontsize=8.0,fontweight="bold",color=INK,zorder=4)
            a.text(xc,cy-2.34,fmt_interval(v),ha="center",va="center",fontsize=7.4,
                   color=MUTED,zorder=4)
        color=(BLUE,OCHRE)[i]
        a.add_patch(FancyArrowPatch((23.25,cy+.08),(28.65,cy+.08),arrowstyle="-|>",
                                    shrinkA=0,shrinkB=0,color=color,lw=1.15,mutation_scale=8.7,zorder=6))
        a.text(1.2,cy-9.6,f"Acq. {i}",va="center",fontsize=7.4,color=color)
        a.text(26.1,cy-9.6,f'Δ{i}  {fmt(d[f"delta{i}"]["estimate"])}',ha="center",va="center",
               fontsize=8.15,color=color,fontweight="bold")
    row=d["interaction"]
    a.text(26.1,0.65,f'I  {fmt(row["estimate"])}   {fmt_interval(row)}',ha="center",va="center",
           fontsize=8.15,color=PLUM,fontweight="bold")
    return a


def plane(fig,original,alternatives,x,letter):
    headline(fig,x-7.5,151.8,letter,original["screen"])
    a=axis(fig,x,98.5,49.0,49.0,f"{letter}-plane")
    lo,hi=COORDS
    a.set(xlim=COORDS,ylim=COORDS,xticks=[-40,-20,0,20],yticks=[-40,-20,0,20])
    a.set_aspect("equal",adjustable="box")
    a.tick_params(axis="y",labelleft=letter=="d")
    # Only the opposite-direction quadrants are shaded.
    for xx,yy,ww,hh in ((lo,0,-lo,hi),(0,lo,hi,-lo)):
        a.add_patch(Rectangle((xx,yy),ww,hh,fc="#F3E7E1",ec="none",zorder=0))
    a.set_facecolor("#F4F8F8")
    a.plot([lo,hi],[lo,hi],color="#667983",lw=.80,ls=(0,(3.7,2.2)),zorder=1)
    a.axhline(0,color="#84969D",lw=.65,zorder=2)
    a.axvline(0,color="#84969D",lw=.65,zorder=2)
    for r in alternatives:
        s,t=pair_values(r)
        require(lo<s<hi and lo<t<hi,"Replay outside common axes")
        kind=r["kind"]
        a.scatter(s,t,marker="o" if kind=="queue" else "^",
                  facecolors="white" if kind=="queue" else TEAL,
                  edgecolors=BLUE if kind=="queue" else "white",linewidths=.77 if kind=="queue" else .5,
                  s=25 if kind=="queue" else 31,zorder=5)
    u,v=pair_values(original)
    require(lo<u<hi and lo<v<hi,"Original point outside common axes")
    a.plot([u,u],[u,v],color=PLUM,lw=1.47,zorder=4)
    a.scatter(u,u,s=15,fc="white",ec=PLUM,lw=.66,zorder=4.2)
    a.scatter(u,v,marker="D",s=57,fc="white",ec=PLUM,lw=1.42,zorder=6)
    if letter=="e":
        value=fmt(original["ties"]["roster"]["interaction"]["estimate"])
        a.text(-25.0,-8.0,f"I\n{value}",ha="right",va="center",fontsize=8.1,
               color=PLUM,fontweight="bold",linespacing=1.13)
    if letter=="f":
        data=next(r for r in alternatives if r["seed"].endswith("23"))
        uu,vv=pair_values(data)
        a.annotate("S23",(uu,vv),xytext=(3,-11),textcoords="offset points",
                   va="top",fontsize=7.6,color=TEAL)
    return a


def draw_interval(ax,row,y,path):
    color=(BLUE,OCHRE)[path]
    vals=[row[k]*1000 for k in FIELDS]
    x,lo,hi=vals
    ax.hlines(y,lo,hi,color=color,lw=.95,zorder=3)
    ax.vlines([lo,hi],y-.055,y+.055,color=color,lw=.63,zorder=3)
    ax.scatter(x,y,s=14.2 if path==0 else 15.6,marker="o" if path==0 else "D",
               fc=color,ec="white",lw=.35,zorder=4)


def evidence(fig,cases,x,letter):
    screen=cases[0]["screen"]
    headline(fig,x-7.5,72.4,letter,screen)
    a=axis(fig,x,15.7,49.0,51.7,f"{letter}-evidence")
    a.set(xlim=(-45,31),ylim=(14.8,-.90),xticks=[-40,-20,0,20],yticks=[])
    a.spines["left"].set_visible(False)
    a.axhspan(-.51,7.55,color="#F1F6F7",zorder=0)
    a.axhspan(8.19,14.49,color="#F7F4F2",zorder=0)
    a.axvline(0,color="#7D919A",lw=.71,zorder=2)
    a.axhline(7.89,color=HAIR,lw=.82,zorder=1)
    for k,r in enumerate(cases):
        require(k<14 and (k<8)==(r["kind"]=="queue"),"Technical repeats are out of layer order")
        y=k+(0.80 if k>=8 else 0)
        a.text(-.045,y,r["seed"][-2:],transform=a.get_yaxis_transform(),
               va="center",ha="right",fontsize=7.6,color=MUTED)
        d=r["ties"]["roster"]
        for j,off in ((0,-.16),(1,.16)):
            q=d[f"delta{j}"]
            require(-45<q["lo"]*1000<=q["hi"]*1000<31,"Interval outside common range")
            draw_interval(a,q,y+off,j)
    txt(fig,x,69.2,"Queues 01–08 · re-splits 21–26",7.4,MUTED)
    return a


def render(data,audit_scripts):
    plt.rcParams.update({
        "font.family":["Arial","DejaVu Sans"],"font.size":7.7,"axes.spines.top":False,
        "axes.spines.right":False,"axes.linewidth":.67,"axes.edgecolor":MUTED,
        "xtick.color":MUTED,"ytick.color":MUTED,"pdf.fonttype":42,
        "svg.fonttype":"none","svg.hashsalt":STEM,"savefig.facecolor":"white",
    })
    fig=plt.figure(figsize=(W/25.4,H/25.4))
    txt(fig,4.5,241.6,"The effect of rescoring depends on the acquisition path",14.6,INK,fontweight="bold")
    txt(fig,4.5,235.0,"Original factorials · D = floor-on minus floor-off loss (×10⁻³) · brackets give nominal 95% intervals",
        8.0,MUTED)
    axs=[]
    sources={s:[r for r in data["runs"] if r["screen"]==s] for s in SCREENS}
    for x,s,letter in zip((4.8,63.7,122.6),SCREENS,"abc",strict=True):
        axs.append(factorial(fig,sources[s][0],x,letter))
    txt(fig,4.8,172.1,"0 = original scale (0.50 K562, 0.35 RPE1 and HepG2) · 1 = unscaled · negative D favors the floor",
        7.6,MUTED)
    txt(fig,4.8,167.8,"Arrows change terminal scoring on each fixed path. Dashed links mark a change of acquisition path.",
        7.6,MUTED)
    rule(fig,4.7,164.7,176,164.7,color=HAIR,lw=.72)
    txt(fig,4.8,160.7,"Paired changes across replays",10.6,INK,fontweight="bold")
    txt(fig,4.8,156.4,"The diagonal marks equal change. The signed vertical displacement from it gives I = Δ₁ − Δ₀.",
        7.55,MUTED)
    for x,s,letter in zip((13.5,70.7,127.9),SCREENS,"def",strict=True):
        axs.append(plane(fig,sources[s][0],sources[s][1:],x,letter))
    txt(fig,4.5,122.4,"Δ₁ (×10⁻³)",8.25,INK,rotation=90,rotation_mode="anchor",ha="center")
    txt(fig,94.2,92.4,"Δ₀ (×10⁻³)",8.25,INK,ha="center")
    shapes=[
        Line2D([],[],ls="",marker="D",ms=5.4,mfc="white",mec=PLUM,label="Original"),
        Line2D([],[],ls="",marker="o",ms=4.8,mfc="white",mec=BLUE,label="Alternative queue"),
        Line2D([],[],ls="",marker="^",ms=5.0,mfc=TEAL,mec="white",label="Capture re-split"),
    ]
    fig.legend(handles=shapes,loc="center left",bbox_to_anchor=(4.5/W,87.5/H),frameon=False,ncol=3,
               handlelength=1,handletextpad=.38,borderaxespad=0,fontsize=7.55,columnspacing=1.12)
    txt(fig,92.5,87.5,"Shaded quadrants: Δ₀ and Δ₁ move in opposite directions.",7.45,MUTED)
    txt(fig,4.8,83.3,"A switch in the floor advantage depends on the signs of the two D endpoints.",
        7.55,MUTED)
    rule(fig,4.7,80.7,176,80.7,color=HAIR,lw=.72)
    txt(fig,4.8,77.8,"All paired changes and their within-replay intervals",10.0,INK,fontweight="bold")
    for x,s,letter in zip((13.5,70.7,127.9),SCREENS,"ghi",strict=True):
        axs.append(evidence(fig,sources[s][1:],x,letter))
    txt(fig,93.8,9.1,"Paired change in floor contrast (×10⁻³) · nominal 95% intervals",7.8,ha="center")
    markers=[
        Line2D([],[],ls="",marker="o",ms=4.8,mfc=BLUE,mec="white",label="Δ₀ · original acquisition scale"),
        Line2D([],[],ls="",marker="D",ms=5.0,mfc=OCHRE,mec="white",label="Δ₁ · acquisition scale one"),
    ]
    fig.legend(handles=markers,loc="center",bbox_to_anchor=(90/W,4.3/H),frameon=False,ncol=2,
               handlelength=1,handletextpad=.38,fontsize=7.6,columnspacing=1.2)
    if audit_scripts:
        sys.path.insert(0,str(audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig,axes=axs,panel_ids=[a.get_label() for a in axs],
            row_groups=[[a.get_label() for a in axs[i:i+3]] for i in (0,3,6)],
            column_groups=[[axs[i].get_label(),axs[i+3].get_label()] for i in (3,4,5)],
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
