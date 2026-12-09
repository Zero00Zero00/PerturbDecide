"""Build Supplementary Figures S5 and S6 from locked results."""
import argparse
from collections import defaultdict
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
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
PACKAGE = Path("NC_Submission_Package_v1.8_20261128")
CODE = PACKAGE / "05_Source_Data_and_Code"
DATA = CODE / "source_data"
R7 = DATA / "R7"
SI = PACKAGE / "03_Supplementary_Information/PerturbDecide_Supplementary_Information_v1.8.md"
WIDTH = 180
SCREENS = {"RPE1": 96, "HepG2": 92}
BUDGETS = (4, 8, 16, 32)
ACTIONS = ("Within", "Outside", "Defer")
OFF = [(a,b) for a in ACTIONS for b in ACTIONS if a != b]
SCALES = ("00", "01", "10", "11")
TIES = ("roster", "variance")
INK, MUTED, GRID = "#253844", "#4B5F69", "#D8E2E5"
TEAL, TEAL_TINT, RUST, RUST_TINT = "#247971", "#E8F3F0", "#A04B2A", "#F8EDE7"
BLUE, ORANGE, PLUM = "#285C79", "#9B5029", "#625078"
DARK, PALE = "#426472", "#EDF2F3"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def binary_hash(x):
    return hashlib.sha256(x).hexdigest()


def source_bundle(root, paths):
    data, manifest = {}, {}
    with ZipFile(root / PACKAGE / "PerturbDecide_v1.8_Source_Data_and_Code.zip") as archive:
        for key, path in paths.items():
            raw = (root/path).read_bytes()
            record = {"path": path.as_posix(), "sha256": binary_hash(raw)}
            if path.is_relative_to(CODE):
                require(archive.read(path.relative_to(PACKAGE).as_posix()) == raw,
                        f"ZIP source mismatch: {path}")
                record["submission_zip_byte_match"] = True
            manifest[key], data[key] = record, raw
    return data, manifest


def tabular(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def close(a,b,message):
    require(math.isclose(a,b,abs_tol=1e-12,rel_tol=0),message)


def build_s5_source(root):
    raw,manifest = source_bundle(root, {
        "full_transitions": DATA/"Figure5_action_transitions.csv",
        "task_states": DATA/"Figure5_task_state_B8_B16.csv",
        "RPE1_contrasts": DATA/"rpe1_contrasts.csv",
        "HepG2_contrasts": DATA/"hepg2_contrasts.csv",
        "supplement": SI,
    })
    groups=defaultdict(dict)
    base=tabular(raw["full_transitions"])
    for r in base:
        key=(r["screen"],int(r["budget"]))
        transition=(r["action_A6"],r["action_floor"])
        require(transition not in groups[key],"Duplicate transition grid entry")
        groups[key][transition]=dict(n=int(r["n_transition"]),term=float(r["contribution"]),
                                      n_tasks=int(r["n_tasks"]),net=float(r["net_delta"]),
                                      ntc_A6=int(r["ntc_A6"]),ntc_floor=int(r["ntc_floor"]))
    require(len(base)==72 and set(groups)=={(s,b) for s in SCREENS for b in BUDGETS},
            "Unexpected transition grid")

    contrast={}
    si=raw["supplement"].decode("utf-8-sig")
    s6=si.split("## Supplementary Table S6 |",1)[1].split("\n## ",1)[0]
    printed={}
    for line in s6.splitlines():
        if line.startswith(("| RPE1 |","| HepG2 |")):
            fields=[s.strip() for s in line.strip("|").split("|")]
            vals=fields[-1].replace("−","-").replace("[",",").replace("]","").split(",")
            printed[fields[0],int(fields[1])]=[float(v) for v in vals]
    require(len(printed)==8,"Could not parse SI Table S6")
    for screen,n in SCREENS.items():
        for q in tabular(raw[f"{screen}_contrasts"]):
            if (q["specification"],q["comparator"])!=("original","A6") or q["budget"]=="mean":
                continue
            budget=int(q["budget"])
            if budget not in BUDGETS:
                continue
            key=(screen,budget)
            triple=[float(q[k]) for k in ("estimate","lo","hi")]
            require([round(x,6) for x in triple]==printed[key],f"SI interval mismatch {key}")
            require(int(q["n_tasks"])==n and int(q["n_draws"])==399 and float(q["planning_scale"])==.35,
                    f"Original Mode 2 setup mismatch {key}")
            contrast[key]=dict(zip(("point","lo","hi"),triple,strict=True))
    require(len(contrast)==8,"Incomplete budget anchors")
    tasks=defaultdict(list)
    for r in tabular(raw["task_states"]):
        key=(r["screen"],int(r["budget"]))
        old,new=(float(r[k]) for k in ("A6_reference_loss","floor_reference_loss"))
        delta=float(r["loss_difference"])
        close(new-old,delta,f"Task loss does not subtract: {key}/{r['target']}")
        tasks[key].append(dict(module=r["module"],target=r["target"],
                               A6=r["A6_action"],floor=r["floor_action"],
                               reference_loss_A6=old,reference_loss_floor=new,difference=delta))
    require(sum(map(len,tasks.values()))==376 and set(tasks)=={(s,b) for s in SCREENS for b in [8,16]},
            "Task state rows changed")
    points=[]
    for (screen,budget),grid in groups.items():
        n=SCREENS[screen]
        require(set(grid)=={(a,b) for a in ACTIONS for b in ACTIONS}
                and sum(r["n"] for r in grid.values())==n
                and {r["n_tasks"] for r in grid.values()}=={n},f"Matrix total mismatch: {screen}/{budget}")
        for ar in ACTIONS:
            close(grid[ar,ar]["term"],0,"Unchanged action has a nonzero contribution")
        estimate=contrast[screen,budget]["point"]
        close(math.fsum(r["term"] for r in grid.values()),estimate,"Contributions do not add to net")
        for r in grid.values():
            close(r["net"],estimate,"Grid net does not match external contrast")
        states=tasks.get((screen,budget),[])
        if states:
            require(len(states)==n and len({(r["module"],r["target"]) for r in states})==n,
                    f"Task set is incomplete {screen}/{budget}")
            for (a,b),r in grid.items():
                selected=[t["difference"] for t in states if (t["A6"],t["floor"])==(a,b)]
                require(len(selected)==r["n"],"Task count disagrees with transition grid")
                close(math.fsum(selected)/n,r["term"],"Task loss disagrees with transition term")
        points.append(dict(screen=screen,budget=budget,n_tasks=n,**contrast[screen,budget],
                           transitions=[dict(action_A6=a,action_floor=b,**grid[a,b])
                                        for a in ACTIONS for b in ACTIONS],
                           task_states=states))
    gaps={b:contrast["RPE1",b]["point"]-contrast["HepG2",b]["point"] for b in BUDGETS}
    fraction=100*(gaps[8]+gaps[16])/sum(gaps.values())
    require(round(fraction,1)==98.2,"Signed cross-screen fraction differs")
    return dict(source_manifest=manifest,points=points,
                between_screen_gap_by_budget=gaps, B8_B16_gap_percent=fraction)


def contrast_record(row):
    return {k:float(row[k]) for k in ("estimate","lo","hi")}


def build_s6_source(root):
    raw,manifest=source_bundle(root,{
        "protocol":CODE/"r7_protocol.json","ledger":R7/"r7_scenario_ledger.csv",
        "contrasts":R7/"r7_all_contrasts.csv","rounds":R7/"r7_round_summary.csv",
        "summary":R7/"r7_summary.json","original_builder":CODE/"build_r7_figure_s6.py",
        "scoring_code":CODE/"r7_score.py","supplement":SI,
    })
    protocol=json.loads(raw["protocol"])
    published=json.loads(raw["summary"])
    require(binary_hash(raw["protocol"])==published["protocol_sha256"],"R7 summary protocol hash changed")
    require(protocol["budgets"]==[0,*BUDGETS] and protocol["screens"]["K562"]["scale"]==.5
            and protocol["draws"]==399 and protocol["min_valid_draws"]==380
            and protocol["min_tasks"]==72,"K562 R7 locked scope changed")
    seeds={"original":[""],"queue":list(map(str,protocol["queue_seeds"])),
           "split":list(map(str,protocol["split_seeds"]))}
    k562=[r for r in tabular(raw["ledger"]) if r["screen"]=="K562"]
    led={(r["kind"],r["seed"]):r for r in k562}
    require(len(k562)==len(led)==15 and set(led)=={(k,s) for k,ss in seeds.items() for s in ss},
            "Planned replays changed")
    rounds=[r for r in tabular(raw["rounds"]) if r["screen"]=="K562"]
    require(len(rounds)==120 and all(int(r["different_choice_tie_rules"])==0 and
                                      int(r["n_rounds"])==32 for r in rounds),
            "Tie-choice agreement of K562 replay paths changed")
    rows={(r["kind"],r["seed"],r["measure"],r["budget"]):r
          for r in tabular(raw["contrasts"]) if r["screen"]=="K562"}
    runs=[]
    for kind,ss in seeds.items():
        for seed in ss:
            row=led[kind,seed]
            require(row["status"]=="complete" and int(row["verified_tasks"])==96
                    and int(row["valid_draws"])==399,f"Partial or failed replay needs explicit rendering: {kind}/{seed}")
            tie={}
            for t in TIES:
                measures=[(s,f"D_{t}_{s}") for s in SCALES]+[("delta",f"scale_delta_{t}")]
                tie[t]={}
                for short,name in measures:
                    rec=rows[kind,seed,name,"mean"]
                    q=contrast_record(rec)
                    require(int(rec["n_tasks"])==96 and int(rec["n_draws"])==399
                            and q["lo"]<=q["hi"],f"Wrong conditional denominator/interval: {kind}/{seed}")
                    per_budget=[float(rows[kind,seed,name,str(b)]["estimate"]) for b in BUDGETS]
                    close(math.fsum(per_budget)/4,q["estimate"],"Equal-budget mean differs")
                    close(float(row[name]),q["estimate"],"Contrast and replay ledger differ")
                    tie[t][short]=q
                close(tie[t]["11"]["estimate"]-tie[t]["00"]["estimate"],
                      tie[t]["delta"]["estimate"],"Paired scale difference lacks numerical closure")
            require(tie["roster"]==tie["variance"],"K562 estimates/intervals differ across tie rules")
            point=all(tie[t]["00"]["estimate"]<0<tie[t]["11"]["estimate"] for t in TIES)
            interval=all(tie[t]["00"]["hi"]<0<tie[t]["11"]["lo"] and
                         tie[t]["delta"]["lo"]>0 for t in TIES)
            require(point==(row["point_reversal_both_ties"]=="True") and
                    interval==(row["interval_reversal_both_ties"]=="True") and (point or not interval),
                    f"P/I classification mismatch for seed {seed}")
            runs.append(dict(kind=kind,seed=seed,status=row["status"],
                             pilot_selected_scale=float(row["selected_scale"]),n_tasks=96,
                             n_draws=399,point=point,interval=interval,tie=tie))
    targets={}
    for kind in ("queue","split"):
        target,minimum,planned=protocol["repeat_targets"][kind]
        subset=[r for r in runs if r["kind"]==kind]
        metrics=dict(planned=planned,evaluable=len(subset),point=sum(r["point"] for r in subset),
                     interval=sum(r["interval"] for r in subset),target=target,minimum_evaluable=minimum)
        receipt=published["stability"][f"K562_{kind}"]
        require([metrics[k] for k in ("planned","evaluable","point","interval")]==
                [receipt[k] for k in ("planned","evaluable","reversed_point","reversed_interval")],
                f"Recurrence summary disagreement: {kind}")
        targets[kind]=metrics
    require([targets[k]["point"] for k in ("queue","split")]==[3,1] and
            [targets[k]["interval"] for k in ("queue","split")]==[1,1],"Unexpected recurrence flags")
    return dict(source_manifest=manifest,runs=runs,recurrence=targets,
                fixed_scale_pair=[.5,1.],averaged_budgets=BUDGETS,n_paired_draws=399,
                min_valid_draws=protocol["min_valid_draws"],min_tasks=protocol["min_tasks"])


def figure(height):
    plt.rcParams.update({
        "font.family":["Arial","DejaVu Sans"],"font.size":7.6,"pdf.fonttype":42,
        "svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False,
        "axes.linewidth":.65,"axes.edgecolor":MUTED,"xtick.color":MUTED,
        "ytick.color":MUTED,"savefig.facecolor":"white",
    })
    fig=plt.figure(figsize=(WIDTH/25.4,height/25.4))
    fig.mm_height=height
    return fig


def txt(fig,x,y,label,size=8,color=INK,**opts):
    return fig.text(x/WIDTH,y/fig.mm_height,label,fontsize=size,color=color,va="center",**opts)


def head(fig,x,y,letter,label):
    txt(fig,x,y,letter,11.5,fontweight="bold")
    txt(fig,x+6,y,label,10.3,fontweight="bold")


def axis(fig,x,y,w,h,label):
    ax=fig.add_axes([x/WIDTH,y/fig.mm_height,w/WIDTH,h/fig.mm_height],label=label)
    ax.tick_params(axis="both",length=2.6,width=.55,pad=2)
    return ax


def rule(fig,x1,y1,x2,y2,**kwargs):
    fig.add_artist(Line2D([x1/WIDTH,x2/WIDTH],[y1/fig.mm_height,y2/fig.mm_height],
                          transform=fig.transFigure,**kwargs))


def export(fig,name,axes,row_groups,audit_scripts):
    folder=HERE/name
    stem=f"Supplementary_Figure_{name}_V7.3"
    plt.rcParams["svg.hashsalt"]=stem
    if audit_scripts:
        sys.path.insert(0,str(audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig,axes=axes,panel_ids=[ax.get_label() for ax in axes],row_groups=row_groups,
            json_out=folder/f"{stem}_alignment.json",strict=True,
        )
    fig.savefig(folder/f"{stem}.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(folder/f"{stem}.svg",metadata={"Date":None})
    fig.savefig(folder/f"{stem}.png",dpi=600)
    plt.close(fig)


def sign(v,places=2):
    if v==0:
        return "0"
    return f"{v:+.{places}f}".replace("-","−")


def matrix(fig,point,y,idx):
    screen=point["screen"]
    grid={(r["action_A6"],r["action_floor"]):r for r in point["transitions"]}
    n=point["n_tasks"]
    changes=sum(grid[a,b]["n"] for a,b in OFF)
    txt(fig,5,y+24.45,screen,8.8,INK,fontweight="bold")
    txt(fig,42.5,y+24.45,f"{changes}/{n} changed",7.6,MUTED,ha="right")
    ax=axis(fig,12,y,30,19.5,f"a{idx}")
    ax.set(xlim=(0,3),ylim=(3,0))
    ax.set_axis_off()
    shades=("#F4F8F8","#E5F0F0","#D6E9E7","#BEDCD8","#9ECBC4","#86BFB6")
    for i,a in enumerate(ACTIONS):
        ax.text(-.24,i+.5,a[0],ha="right",va="center",fontsize=7.7,color=MUTED)
        ax.text(i+.5,-.25,a[0],ha="center",va="center",fontsize=7.7,color=MUTED)
        for j,b in enumerate(ACTIONS):
            value=grid[a,b]["n"]
            fill="#E3E8EA" if i==j else shades[min(5,value)]
            ax.add_patch(Rectangle((j+.026,i+.03),.948,.94,fc=fill,ec="none"))
            ax.text(j+.5,i+.51,str(value),ha="center",va="center",fontsize=9.15,
                    color=INK if value else MUTED,fontweight="bold" if i!=j and value else "normal")
    return ax


def bridge(fig,point,x,label):
    screen=point["screen"]
    head(fig,x,142.8,label,screen)
    net_colour=RUST if point["point"]>0 else TEAL
    direction="Loss rises" if point["point"]>0 else "Loss falls"
    txt(fig,x+20.7,142.8,direction,7.75,net_colour,fontweight="bold")
    ax=axis(fig,x,64.5,38.5,64,f"{label}-bridge")
    ax.set(xlim=(-40,50),ylim=(6.70,-.70),xticks=[-40,0,40],yticks=[])
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.axhspan(-.42,.42,color="#F4EEE9",lw=0,zorder=0)
    ax.axvline(0,color=MUTED,lw=.72,zorder=1)
    ax.axhline(5.55,color=GRID,lw=.60)
    arrow_by_ab={(r["action_A6"],r["action_floor"]):r for r in point["transitions"]}
    acc=0.
    for i,(a,b) in enumerate(OFF):
        value=arrow_by_ab[a,b]["term"]*1000
        end=acc+value
        left,right=sorted((acc,end))
        color=RUST if value>0 else TEAL if value<0 else MUTED
        if value:
            ax.add_patch(Rectangle((left,i-.216),right-left,.432,fc=color,ec="none",zorder=3))
            ax.add_patch(Rectangle((left,i+.116),right-left,.10,fc=INK,ec="none",alpha=.16,zorder=4))
            ax.vlines(end,i-.22,i+.22,color=INK,lw=.52,zorder=4)
        else:
            ax.scatter(acc,i,marker="o",s=13,fc="white",ec=MUTED,lw=.75,zorder=4)
        if i<5:
            ax.vlines(end,i+.22,i+.78,color="#6C828A",lw=.73,zorder=2)
        else:
            ax.vlines(end,i+.22,5.55,color="#6C828A",lw=.73,zorder=2)
        if label=="b":
            ax.text(-.083,i,f"{a[0]} → {b[0]}",transform=ax.get_yaxis_transform(),
                    ha="right",va="center",fontsize=7.8,color=MUTED)
        ax.text(1.285,i,sign(value),transform=ax.get_yaxis_transform(),ha="right",va="center",
                fontsize=7.8,color=color)
        acc=end
    close(acc,point["point"]*1000,"Rendered bridge does not close")
    left,right=sorted((0,acc))
    color=RUST if acc>0 else TEAL
    ax.add_patch(Rectangle((left,6-.23),right-left,.46,fc=INK,ec="none",zorder=3))
    ax.vlines(acc,5.77,6.23,color=color,lw=1.45,zorder=4)
    if label=="b":
        ax.text(-.083,6,"Net",transform=ax.get_yaxis_transform(),ha="right",va="center",
                fontsize=8.1,fontweight="bold")
    ax.text(1.285,6,sign(acc),transform=ax.get_yaxis_transform(),ha="right",va="center",
            fontsize=9.5,color=color,fontweight="bold")
    return ax


def s5_budgets(fig,data):
    head(fig,4,52.6,"d","The net effect depends on the packet budget")
    ax=axis(fig,18,14.3,154,29.5,"d-budget")
    ax.set(xlim=(2,34),ylim=(-66,54),xticks=BUDGETS,yticks=[-60,-30,0,30])
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=.55)
    ax.axhline(0,color=MUTED,lw=.65)
    ax.axvspan(14.7,17.3,color="#F0F4F5",zorder=0)
    for screen,marker,color in (("RPE1","o",PLUM),("HepG2","D",BLUE)):
        rows=[r for r in data["points"] if r["screen"]==screen]
        x=[r["budget"] for r in rows]
        ax.vlines(x,[1000*r["lo"] for r in rows],[1000*r["hi"] for r in rows],color=color,lw=1.19,zorder=2)
        ax.scatter(x,[1000*r["point"] for r in rows],marker=marker,s=32 if screen=="RPE1" else 16,
                   color=color if screen=="HepG2" else "white",edgecolor=color,lw=.95,zorder=3,label=screen)
    ax.set_ylabel("Net loss difference\n(×10⁻³)",fontsize=7.6,labelpad=3)
    ax.legend(loc="center right",bbox_to_anchor=(1.,1.17),ncol=2,frameon=False,
              handletextpad=.2,fontsize=7.5,columnspacing=1.25)
    ax.text(8,-17,"Fig. 6",fontsize=7.6,color=MUTED,ha="center",va="center")
    ax.text(16,1.05,"B16 detailed above",transform=ax.get_xaxis_transform(),
            fontsize=7.6,color=MUTED,ha="center",va="center")
    ax.text(31.8,15,"RPE1 below zero at B32",fontsize=7.6,color=PLUM,ha="right",va="center")
    txt(fig,95,8.0,"Added packets",7.7,ha="center")
    txt(fig,95,3.5,
        f'B8 and B16 account for {data["B8_B16_gap_percent"]:.1f}% of the signed four-budget between-screen gap.',
        7.5,MUTED,ha="center")
    return ax


def draw_s5(data,audit_scripts):
    fig=figure(149)
    head(fig,4,142.8,"a","Action counts")
    txt(fig,4,136.2,"16 packets · rows A6, columns A6-floor",7.55,MUTED)
    point={p["screen"]:p for p in data["points"] if p["budget"]==16}
    a=[matrix(fig,point[s],y,i) for i,(s,y) in enumerate(zip(SCREENS,(104,67),strict=True),1)]
    txt(fig,4,59.1,"W within  ·  O outside  ·  D defer",7.55,MUTED)
    txt(fig,67,136.2,"Algebraic sum at 16 packets · A6-floor − A6 loss (×10⁻³)",8.0,MUTED)
    b=bridge(fig,point["RPE1"],67,"b")
    c=bridge(fig,point["HepG2"],126,"c")
    rule(fig,4,56.0,176,56.0,color=GRID,lw=.72)
    d=s5_budgets(fig,data)
    export(fig,"S5",[*a,b,c,d],[["b-bridge","c-bridge"]],audit_scripts)


def add_interval(ax,y,q,marker,color,size=27,alpha=1.0):
    estimate,lo,hi=(q[k]*1000 for k in ("estimate","lo","hi"))
    ax.hlines(y,lo,hi,color=color,lw=1.02,alpha=alpha,zorder=3)
    ax.vlines([lo,hi],y-.075,y+.075,color=color,lw=.80,alpha=alpha,zorder=3)
    ax.scatter(estimate,y,marker=marker,s=size,fc=color,ec="white",lw=.45,alpha=alpha,zorder=5)
    return estimate


def s6_original(fig,data):
    head(fig,4,132.7,"a","The original run reversed")
    txt(fig,4,126.4,"Original split and queue · 0 = 0.50, 1 = 1.00",7.8,MUTED)
    run=next(r for r in data["runs"] if r["kind"]=="original")["tie"]["roster"]
    ax=axis(fig,17,87.4,72,30,"a-original")
    ax.set(xlim=(-20,20),ylim=(-.45,3.70),xticks=[-20,-10,0,10,20],yticks=[])
    ax.spines["left"].set_visible(False)
    ax.axvline(0,color=MUTED,lw=.68)
    x0=run["00"]["estimate"]*1000
    x1=run["11"]["estimate"]*1000
    ax.add_patch(FancyArrowPatch((x0,2.58),(x1,2.58),arrowstyle="-|>",color="#617887",
                                 lw=1.08,mutation_scale=8,shrinkA=0,shrinkB=0,zorder=2))
    for suf,marker,color in (("00","o",BLUE),("11","D",ORANGE)):
        px=add_interval(ax,2.03,run[suf],marker,color,34)
        ax.vlines(px,2.13,2.55,color=color,lw=.65,zorder=2)
        dx,align=(-.3,"right") if suf=="00" else (0,"center")
        ax.text(px+dx,2.92,f'D{suf}  {sign(px)}',ha=align,va="center",
                fontsize=8.35,fontweight="bold",color=color)
    ax.text(-.047,2.03,"Both",transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=7.4,color=MUTED)
    for y,suf,mark in ((1.03,"01","D"),(.23,"10","o")):
        add_interval(ax,y,run[suf],mark,QUIET,23,.85)
        ax.text(-.047,y,f"D{suf}",transform=ax.get_yaxis_transform(),ha="right",
                va="center",fontsize=7.6,color=MUTED)
    txt(fig,53,121.4,"Acquisition and terminal scales changed together",7.65,INK,ha="center")
    txt(fig,53,78.9,"Floor-on minus floor-off loss (×10⁻³)",7.7,ha="center")
    return ax


QUIET="#60727D"


def s6_gate(fig,data):
    head(fig,100,132.7,"b","Both fell three reversals short")
    for kind,label,yy in (("queue","Alternative queues",112.8),("split","Capture re-splits",90.4)):
        row=data["recurrence"][kind]
        n,to,hit=row["planned"],row["target"],row["point"]
        txt(fig,101,yy+9.0,label,8.2,INK,fontweight="bold")
        txt(fig,101,yy+4.6,f"{hit}/{n} point reversals",7.65,BLUE)
        x0,dx=101,9.25
        gx=x0+dx*to-.43
        txt(fig,gx,yy+4.6,f"Target {to}/{n}",7.65,PLUM,ha="center")
        for i in range(n):
            x=x0+i*dx
            color=BLUE if i<row["interval"] else "#6B99AC" if i<hit else "#E8EEF0"
            rect=Rectangle((x/WIDTH,(yy-2.55)/fig.mm_height),(dx-.85)/WIDTH,4.25/fig.mm_height,
                           fc=color,ec="none",transform=fig.transFigure)
            fig.add_artist(rect)
            if i<hit:
                rule(fig,x+.45,yy+1.25,x+dx-1.3,yy+1.25,color="white",alpha=.23,lw=.52)
            if i<row["interval"]:
                cx=x+(dx-.85)/2
                cy=yy-.43
                verts=[((cx+xx)/WIDTH,(cy+ddy)/fig.mm_height) for xx,ddy in
                       ((0,1.2),(1.1,0),(0,-1.2),(-1.1,0))]
                fig.add_artist(Polygon(verts,fc="white",ec="none",transform=fig.transFigure))
        rule(fig,gx,yy-3.55,gx,yy+2.55,color=PLUM,lw=1.09)
        bracket_y=yy-4.40
        left=x0+dx*hit-.43
        rule(fig,left,bracket_y,gx,bracket_y,color=PLUM,lw=.76)
        rule(fig,left,bracket_y,left,bracket_y+.91,color=PLUM,lw=.76)
        rule(fig,gx,bracket_y,gx,bracket_y+.91,color=PLUM,lw=.76)
        txt(fig,101,yy-6.3,f'{row["evaluable"]}/{n} eval. · min {row["minimum_evaluable"]}',
            7.45,MUTED)
        txt(fig,(left+gx)/2,yy-7.2,f'{to-hit} short',7.55,PLUM,ha="center",fontweight="bold")
    txt(fig,110,78.9,"◆  Interval-supported reversal (within the point count)",7.45,MUTED)


def s6_replays(fig,data,kind,x,letter,title):
    head(fig,x-10,70.0,letter,title)
    ax=axis(fig,x,18.4,72,46.3,f"{letter}-replays")
    ax.set(xlim=(-20,20),ylim=(7.60,-.65),xticks=[-20,-10,0,10,20],yticks=[])
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.axvline(0,color=MUTED,lw=.68,zorder=1)
    cases=sorted((row for row in data["runs"] if row["kind"]==kind),key=lambda r:r["seed"])
    for i,case in enumerate(cases):
        label="I" if case["interval"] else "P" if case["point"] else "–"
        if case["point"]:
            ax.axhspan(i-.410,i+.407,color="#E1EDF1" if case["interval"] else "#EDF4F5",zorder=0)
        else:
            ax.axhline(i+.48,color="#EEF2F3",lw=.48,zorder=0)
        tie=case["tie"]["roster"]
        left,right=[tie[s]["estimate"]*1000 for s in ("00","11")]
        ax.plot((left,right),(i-.15,i+.15),color="#68808A" if case["point"] else "#A5B1B6",
                lw=1.0 if case["point"] else .7,zorder=2)
        add_interval(ax,i-.15,tie["00"],"o",BLUE)
        add_interval(ax,i+.15,tie["11"],"D",ORANGE)
        ax.text(-.035,i,case["seed"][-2:],transform=ax.get_yaxis_transform(),
                ha="right",va="center",fontsize=7.65,color=INK)
        ax.text(-.135,i,label,transform=ax.get_yaxis_transform(),ha="left",va="center",
                fontsize=7.55,color=BLUE if case["point"] else MUTED,fontweight="bold" if case["point"] else "normal")
    if kind=="split":
        ax.axhspan(5.50,7.6,color="white",zorder=0.5)
    return ax


def draw_s6(data,audit_scripts):
    fig=figure(139)
    a=s6_original(fig,data)
    s6_gate(fig,data)
    rule(fig,4,75.25,176,75.25,color=GRID,lw=.72)
    c=s6_replays(fig,data,"queue",14,"c","Alternative queues")
    d=s6_replays(fig,data,"split",101,"d","Capture-block re-splits")
    txt(fig,94,11.1,"Floor-on minus floor-off loss (×10⁻³)",7.7,ha="center")
    handles=[Line2D([],[],ls="",marker=m,color=c,ms=4.8,label=label)
             for m,c,label in (("o",BLUE,"D00 · both 0.50"),("D",ORANGE,"D11 · both 1.00"))]
    fig.legend(handles=handles,loc="center left",bbox_to_anchor=(4/180,4.70/139),
               frameon=False,ncol=2,fontsize=7.45,handlelength=.95,columnspacing=.8,
               handletextpad=.35,borderaxespad=0)
    txt(fig,74,4.7,"P point reversal  ·  I with interval support  ·  – no negative-to-positive reversal",
        7.45,MUTED)
    export(fig,"S6",[a,c,d],[["c-replays","d-replays"]],audit_scripts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure",choices=["S5","S6","both"],default="both")
    parser.add_argument("--refresh-source",type=Path,metavar="PROJECT_ROOT")
    parser.add_argument("--audit-scripts",type=Path)
    args=parser.parse_args()
    for name,extract,draw in (("S5",build_s5_source,draw_s5),("S6",build_s6_source,draw_s6)):
        if args.figure not in (name,"both"):
            continue
        folder=HERE/name
        folder.mkdir(exist_ok=True)
        source=folder/"figure_source.json"
        if args.refresh_source:
            data=extract(args.refresh_source)
            source.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
        else:
            data=json.loads(source.read_text(encoding="utf-8"))
        draw(data,args.audit_scripts)


if __name__=="__main__":
    main()
