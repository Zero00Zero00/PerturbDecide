"""Render the V7.3 S2 and S3 comparisons from archived manuscript derivatives."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = Path("NC_Submission_Package_v1.8_20261128")
ARCHIVE = Path("PlanA_v1.7_Blind_Recheck_20261122")
CODE = PACKAGE / "05_Source_Data_and_Code"
REPLAY = ARCHIVE / "step3b_replogle_and_cost/results_k562_local_verified_20261128"
DATA = CODE / "source_data"
WIDTH = 180
INK, MUTED, GRID = "#24363F", "#4E5F68", "#E0E7E8"
TEAL, BLUE, PLUM, OCHRE = "#156D65", "#2C5270", "#744D74", "#89602C"
QUIET = "#68777B"
BUDGETS = (0, 4, 8, 16, 32)
MODALITIES = ("Arrayed well-based", "Targeted sub-pool", "Pooled Perturb-seq")
POLICIES = {"A6": ("o", TEAL), "A4-cov": ("s", BLUE), "A4-diag": ("D", OCHRE),
            "Equal": ("x", QUIET)}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_source(root, paths):
    payloads, manifest = {}, {}
    with ZipFile(root / PACKAGE / "PerturbDecide_v1.8_Source_Data_and_Code.zip") as zipped:
        for key, path in paths.items():
            contents = (root / path).read_bytes()
            entry = {"path": path.as_posix(), "sha256": digest(contents)}
            if path.is_relative_to(CODE):
                require(zipped.read(path.relative_to(PACKAGE).as_posix()) == contents,
                        f"Packaged source disagrees with the expanded copy: {path}")
                entry["submission_zip_byte_match"] = True
            payloads[key], manifest[key] = contents, entry
    return payloads, manifest


def tabular(raw, delimiter=","):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter=delimiter))


def frontier(points):
    best_risk, coords = math.inf, []
    for cost, risk in sorted({(r["incremental_A_usd"], r["risk"]) for r in points}):
        if risk < best_risk:
            coords.append((cost, risk))
            best_risk = risk
    return coords


def extract_s2(root):
    raw, manifest = read_source(root, {
        "paired_csv": DATA / "Figure6a_paired_risk.csv",
        "cost_csv": DATA / "Figure6b_d_cost_points.csv",
        "protocol_lock": DATA / "step3b_protocol_lock.json",
        "pricing_code": CODE / "step4_cost_frontier.py",
        "priced_replay": REPLAY / "step4_cost_frontier_results.json",
        "verified_replay": REPLAY / "step3b_replogle_results.json",
        "historical_figure": ARCHIVE / "Figure6_K562_v1.8/plot_figure6.py",
        "replay_code": ARCHIVE / "step3b_replogle_and_cost/step3b_replogle_replay.py",
    })
    receipt = json.loads(raw["priced_replay"])
    require(receipt["step3b_results_sha256"] == digest(raw["verified_replay"]),
            "Cost receipt refers to a different replay")
    replay = json.loads(raw["verified_replay"])
    lock = json.loads(raw["protocol_lock"])["cost"]
    require(lock == receipt["cost_lock"], "Cost lock differs from pricing receipt")
    midpoint = lock["quotes"].index("mid")
    locked_rows = [r for r in receipt["rows"]
                   if (r["domain"], r["normalization"], r["family"], r["quote"], r["yield_multiplier"])
                   == ("primary", "SDI", "Layer_B", "mid", 2.5)]
    csv_rows = tabular(raw["cost_csv"])
    csv_map = {(r["modality"], r["policy"], int(r["budget_packets"])): r for r in csv_rows}
    expected = {(m, q, b) for m in MODALITIES for q in POLICIES for b in BUDGETS}
    require(len(csv_rows) == len(locked_rows) == 60 and set(csv_map) == expected, "Cost grid changed")
    stages = {}
    for s in replay["scenarios"]["SDI/Layer_B"]["snapshots"]:
        stages[(s["policy"], s["budget_packets"])] = s["A_by_block"]
    point_fields = ("modality", "policy", "budget_packets", "spent_packets", "risk",
                    "incremental_A_usd", "on_joint_frontier", "A_blocks", "A_retained", "A_loaded",
                    "A_capture_units", "A_capture_usd", "A_library_usd", "A_setup_usd",
                    "A_sequencing_usd", "A_fixed_usd")
    points = []
    for r in locked_rows:
        m, q, b = (r[k] for k in ("modality", "policy", "budget_packets"))
        base = csv_map[m, q, b]
        for field in ("risk", "incremental_A_usd", "total_usd"):
            require(math.isclose(r[field], float(base[field]), rel_tol=0, abs_tol=1e-12),
                    f"Cost CSV mismatch: {m}, {q}, {b}, {field}")
        require((base["on_joint_frontier"] == "True") == r["on_joint_frontier"]
                and int(base["spent_packets"]) == r["spent_packets"], "Cost flags differ")
        block = stages[q, b]
        retained = sum(block.values())
        loaded = [math.ceil(2.5 * n) for n in block.values() if n]
        rule = lock["modalities"][m]
        capacity = rule["loaded_cells_per_unit"]
        units = [math.ceil(n / capacity) for n in loaded]
        require((retained, sum(loaded), len(loaded), sum(units))
                == (r["A_retained"], r["A_loaded"], r["A_blocks"], r["A_capture_units"]),
                f"Physical ledger mismatch: {m}, {q}, {b}")
        handling, minimum = (rule[k][midpoint] for k in
                             ("handling_usd_per_loaded_cell", "capture_minimum_usd_per_unit"))
        capture = sum((u-1)*max(capacity*handling, minimum)
                      + max((n-(u-1)*capacity)*handling, minimum) for n, u in zip(loaded, units))
        library = retained*rule["library_usd_per_retained_cell"][midpoint] + sum(units)*rule["library_usd_per_unit"][midpoint]
        setup = sum(units)*rule["setup_usd_per_unit"][midpoint]
        seq = max(lock["sequencing_minimum_usd_per_stage"][midpoint],
                  retained*rule["read_pairs_per_retained_cell"][midpoint]
                  * lock["sequencing_usd_per_million_pairs"][midpoint]/1e6) if retained else 0
        fixed = rule["acquisition_fixed_usd"][midpoint] if retained else 0
        np.testing.assert_allclose([capture, library, setup, seq, fixed, capture+library+setup+seq+fixed],
                                   [r[k] for k in point_fields[-5:]]+[r["incremental_A_usd"]],
                                   atol=.005, rtol=0)
        row = {k: r[k] for k in point_fields}
        row["retained_by_block"] = block
        points.append(row)
    for m in MODALITIES:
        group = [r for r in points if r["modality"] == m]
        require(set(frontier(group)) == {(r["incremental_A_usd"], r["risk"]) for r in group
                                         if r["on_joint_frontier"]}, f"Frontier disagrees: {m}")

    paired = []
    for r in tabular(raw["paired_csv"]):
        series = replay["verification"]["primary"]["scenarios"][r["scale"] + "/Layer_B"]
        i = int(r["budget_packets"])
        record = next(x["metrics"]["risk"] for x in series["comparisons"]
                      if (x["left"], x["right"], x["budget_packets"]) == ("A6", "A4-cov", i))
        delta, low, high = (float(r[key]) for key in ("risk_delta", "ci_low", "ci_high"))
        np.testing.assert_allclose([delta, low, high], [record["delta"], *record["ci95"]],
                                   atol=1e-12, rtol=0)
        require(int(r["bootstrap_draws"]) == series["bootstrap_complete_draws"] == 399
                and int(r["tasks"]) == series["n_verified_tasks"] == 96, "Paired analysis scope changed")
        require(tuple(int(r[k]) for k in ("wins", "ties", "losses"))
                == tuple(record[k] for k in ("win", "tie", "loss")), "Paired counts changed")
        paired.append(dict(scale=r["scale"], budget=i, delta=delta, low=low, high=high))
    require(len(paired) == 10 and {(r["scale"], r["budget"]) for r in paired}
            == {(s, b) for s in ("SDI", "log1p_CPM") for b in BUDGETS}, "Paired grid changed")
    for row in paired:
        if row["scale"] == "SDI":
            a6 = next(p["risk"] for p in points if (p["modality"], p["policy"], p["budget_packets"])
                      == (MODALITIES[0], "A6", row["budget"]))
            a4 = next(p["risk"] for p in points if (p["modality"], p["policy"], p["budget_packets"])
                      == (MODALITIES[0], "A4-cov", row["budget"]))
            require(abs(a6-a4-row["delta"]) < 1e-12, "Paired and frontier risks differ")
    choices = {}
    for m in MODALITIES:
        eligible = [r for r in points if r["modality"] == m and r["incremental_A_usd"] <= 3000]
        winner = min(eligible, key=lambda r: (r["risk"], r["incremental_A_usd"]))
        choices[m] = {k: winner[k] for k in ("policy", "budget_packets", "risk", "incremental_A_usd")}
    require([choices[m]["budget_packets"] for m in MODALITIES] == [16, 0, 0]
            and choices[MODALITIES[0]]["policy"] == "A4-diag", "$3k readout differs")
    return dict(source_manifest=manifest, middle_cost_params=lock, paired=paired,
                points=points, hypothetical_3000_usd_cap=choices)


def extract_s3(root):
    raw, manifest = read_source(root, {
        "tact_summary": DATA / "Supplementary_Figure_S3_Tact_summary.json",
        "threshold_tests": DATA / "CB_Derived/tact_test_reporting.tsv",
        "historical_figure": ARCHIVE / "Figure4_CF_v1.8/build_tact_panel.py",
        "prediction_lock": ARCHIVE / "03_Locked_Data_and_Ledgers/tact_9_target_prediction_lock.json",
    })
    summary = json.loads(raw["tact_summary"])
    require(summary["prediction_lock_sha256"] == digest(raw["prediction_lock"]),
            "Unexpected Tact prediction lock")
    rows = sorted(summary["rows"], key=lambda r: r["locked_rank"])
    thresholds = tabular(raw["threshold_tests"], "\t")
    t = {(r["target"], r["direction"]): r for r in thresholds}
    require(len(rows) == 9 and len(t) == len(thresholds) == summary["holm_family"] == 18,
            "Unexpected Tact panel or test count")
    for key, rank in (("B7_B9", "locked_rank"), ("theta", "actual_rank")):
        require([r[rank] for r in sorted(rows, key=lambda r: -r[key])] == list(range(1,10)),
                f"Stored ranks disagree for {key}")
        require(len({r[key] for r in rows}) == 9, f"Ties in {key} require a rank check")
    for r in rows:
        require(r["n"] == 3 and set(r["donors"]) == set("DEH")
                and abs(mean(r["donors"].values()) - r["theta"]) < 1e-12,
                f"Donor equal mean disagrees: {r['target']}")
        for side in ("above", "below"):
            check = t[r["target"], side]
            require(int(check["n"]) == 3 and int(check["df"]) == 2
                    and float(check["alpha"]) == summary["holm_alpha"]
                    and abs(float(check["mean_b"]) + r["theta"]) < 1e-12
                    and abs(float(check["locked_Holm_p"]) - r[f"Holm_{side}"]) < 1e-12
                    and abs(float(check["contrast_to_threshold"]) + r["theta"]
                            + summary["threshold_b"]) < 1e-12, "Threshold report disagrees")
        expected = ("confirmed_below" if r["Holm_below"] < .05 else
                    "confirmed_above" if r["Holm_above"] < .05 else "unresolved")
        require(r["status"] == expected, "Holm decision label disagrees")
    require({r["target"] for r in rows if r["status"] == "confirmed_below"} == {"ATP2A3","HEXDC"},
            "Unexpected Below targets")
    require({r["target"] for r in rows if r["out_of_training"]} == {"CD3G", "VAV1", "LAT"},
            "Unexpected extrapolation flags")
    top_predicted = [r["target"] for r in rows[:3]]
    top_observed = [r["target"] for r in sorted(rows, key=lambda r:r["actual_rank"])[:3]]
    require(top_observed == ["SIK3", "GPI", "ATP2A2"]
            and not set(top_predicted) & set(top_observed), "Top-three overlap disagrees")
    donor_ranks = {}
    for d in "DEH":
        v = [r["donors"][d] for r in rows]
        require(len(set(v)) == 9, f"Ties in donor {d} require mid-ranks")
        donor_ranks[d] = np.argsort(np.argsort(v))
    rho = {a+b: float(np.corrcoef(donor_ranks[a], donor_ranks[b])[0,1])
           for a,b in ("DE", "DH", "EH")}
    require([round(rho[k],3) for k in ("DE","DH","EH")] == [-.383, .067, -.733],
            "Donor Spearman values do not match the SI")
    return dict(source_manifest=manifest, locked_summary=summary, threshold_tests=thresholds,
                top_predicted=top_predicted, top_observed=top_observed,
                rho_by_donor_pair=rho)


def text(fig, x, y, label, size=8, color=INK, **opts):
    return fig.text(x/WIDTH, y/fig.mm_height, label, fontsize=size, color=color, va="center", **opts)


def title(fig, x, y, letter, heading):
    text(fig, x, y, letter, 11.1, fontweight="bold")
    text(fig, x+6, y, heading, 10.2, fontweight="bold")


def axis(fig, x, y, w, h):
    ax = fig.add_axes([x/WIDTH,y/fig.mm_height,w/WIDTH,h/fig.mm_height])
    ax.tick_params(axis="both", length=2.5, width=.55, pad=2)
    return ax


def figure(height):
    plt.rcParams.update({
        "font.family": ["Arial","DejaVu Sans"], "font.size": 7.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .65, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH/25.4, height/25.4))
    fig.mm_height = height
    return fig


def rule(fig, x1, y1, x2, y2, **opts):
    fig.add_artist(Line2D([x1/WIDTH,x2/WIDTH], [y1/fig.mm_height,y2/fig.mm_height],
                          transform=fig.transFigure, **opts))


def export(fig, label, audited_axes, rows, audit_scripts):
    directory = HERE / label
    stem = f"Supplementary_Figure_{label}_V7.3"
    plt.rcParams["svg.hashsalt"] = stem
    if audit_scripts:
        sys.path.insert(0, str(audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(
            fig, axes=audited_axes, panel_ids=[ax.get_label() for ax in audited_axes],
            row_groups=rows, json_out=directory/f"{stem}_alignment.json", strict=True,
        )
    fig.savefig(directory/f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(directory/f"{stem}.svg", metadata={"Date": None})
    fig.savefig(directory/f"{stem}.png", dpi=600)
    plt.close(fig)


def s2_paired(fig, data):
    title(fig,4,141,"a","Score-dependent reversals")
    text(fig,13,132,"Paired risk difference (A6 − A4-cov)",8)
    ax = axis(fig,13,99,46,28)
    ax.set_label("a")
    ax.set(xlim=(-1.2,33.4), ylim=(-.039,.054), xticks=BUDGETS, yticks=[-.03,0,.03])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.55)
    ax.axhline(0, color=MUTED, lw=.75)
    for scale, color, marker, label in (("SDI", TEAL,"o","I-calibrated log-module"),
                                         ("log1p_CPM", PLUM,"s","log1p CPM")):
        rows = sorted((r for r in data if r["scale"] == scale), key=lambda r:r["budget"])
        x,y = ([r[k] for r in rows] for k in ("budget","delta"))
        ax.vlines(x, [r["low"] for r in rows], [r["high"] for r in rows], color=color, lw=1.05,zorder=3)
        ax.plot(x,y,marker=marker,color=color,ms=4.0,lw=1.25,
                mfc=color if scale=="SDI" else "white",label=label,zorder=4)
    ax.legend(loc="center left", bbox_to_anchor=(-.02,-14/28), frameon=False, borderaxespad=0,
              fontsize=7.5, ncol=2, handlelength=1.25, handletextpad=.35, columnspacing=.8)
    text(fig,36,91,"Follow-up budget (packets)",7.8,ha="center")
    return ax


def prism(ax, center, form):
    """Schematic orthographic well plate or capture cartridge (not to scale)."""
    cx,cy = center
    u,v = np.array([1.,-.24]), np.array([.55,.48])
    depth = 2.1
    origin = np.array([cx-13.5,cy-1.])
    def pos(a,b,z=0):
        return origin + a*u + b*v + np.array([0.,z])
    shape = [pos(a,b) for a,b in ((0,0),(21,0),(21,9),(0,9))]
    shade, face, edge = [("#C0B3A2","#EEE7DB","#776957"),
                         ("#A6BFBC","#DFEEEB","#4C706D"),
                         ("#AABAC9","#E0E9F0","#4C667A")][form]
    ax.add_patch(Ellipse((cx-.2,cy-6.5),30,3.8,fc="#84969A",ec="none",alpha=.17))
    for j,k in ((0,1),(1,2)):
        ax.add_patch(Polygon([shape[j],shape[k],shape[k]-[0,depth],shape[j]-[0,depth]],
                             fc=shade,ec=edge,lw=.65,joinstyle="round"))
    ax.add_patch(Polygon(shape,fc=face,ec=edge,lw=.75,joinstyle="round"))
    if form == 0:
        for i in range(6):
            for j in range(4):
                pt=pos(2.7+3.1*i,1.48+1.94*j)
                ax.add_patch(Ellipse(pt,1.83,.78,angle=-13,fc="#C9BAA7",ec=edge,lw=.37))
                ax.add_patch(Ellipse(pt+[.03,-.13],1.02,.32,angle=-13,fc="#8E7863",ec="none"))
    else:
        window=[pos(a,b) for a,b in ((3,1.6),(18.1,1.6),(18.1,7.4),(3,7.4))]
        ax.add_patch(Polygon(window,fc="#F8FAFA",ec=edge,lw=.55))
        if form == 1:
            for a,b in ((6,3.1),(10.5,3.1),(15,3.1),(6,6.0),(10.5,6.0),(15,6.0)):
                ax.add_patch(Ellipse(pos(a,b),2.6,1.30,angle=-13,fc=shade,ec=edge,lw=.42))
        else:
            for b in (2.7,4.5,6.3):
                pts=[pos(a,b) for a in (4.5,16.6)]
                ax.plot(*zip(*pts),c=edge,lw=.6)
                for a in (6,10.4,15):
                    ax.add_patch(Ellipse(pos(a,b),1.42,.78,angle=-13,fc=shade,ec=edge,lw=.38))


def s2_units(fig, data):
    title(fig,67,141,"b","One path, three modeled price tags")
    focus = [next(r for r in data["points"] if (r["modality"],r["policy"],r["budget_packets"])
                  == (m,"A6",4)) for m in MODALITIES]
    b4 = focus[0]
    text(fig,67,133.5, f'A6 at 4 packets   ·   {b4["A_retained"]} retained → {b4["A_loaded"]} loaded across {b4["A_blocks"]} blocks',8.3)
    text(fig,67,128.8, "Model: 40% recovery · load 2.5× per block and round up",7.6,MUTED)
    illustration = axis(fig,67,109,109,19)
    illustration.set(xlim=(0,109),ylim=(0,19))
    illustration.set_axis_off()
    settings = data["middle_cost_params"]
    mid = settings["quotes"].index("mid")
    for i,(x,m,r) in enumerate(zip((84,121.5,159),MODALITIES,focus,strict=True)):
        prm=settings["modalities"][m]
        cap=prm["loaded_cells_per_unit"]
        handling=prm["handling_usd_per_loaded_cell"][mid]
        floor=prm["capture_minimum_usd_per_unit"][mid]
        setup=prm["setup_usd_per_unit"][mid]
        prism(illustration,(x-67,12.9),i)
        text(fig,x,110.5,("Arrayed wells","Targeted sub-pool","Pooled capture")[i],
             8.2,ha="center",fontweight="bold")
        text(fig,x,105.4,f'{cap:,} loaded cells/unit',7.6,MUTED,ha="center")
        text(fig,x,100.8,rf'\${handling:g}/cell · '+(rf'\${floor:,} min.' if floor else rf'\${setup:,} setup'),
             7.5,MUTED,ha="center")
        text(fig,x,94.3,f'${r["incremental_A_usd"]/1000:.2f}k',11.3,TEAL if i==0 else BLUE,
             ha="center",fontweight="bold")
    text(fig,121.5,88.0,
         "14 units charged in each model · capture charge is max(handling, minimum)",
         7.5,MUTED,ha="center")
    text(fig,121.5,84.4,"Pooled library charge: $500 more per unit than targeted",
         7.5,MUTED,ha="center")


def risk_panel(fig, x, label, modality, data, max_x, ticks):
    ax = axis(fig,x,24,48,45)
    ax.set_label(label)
    title(fig,x-3.5,74.5,label,modality)
    ax.set(xlim=(-max_x*.046,max_x), ylim=(.137,.272), xticks=ticks, yticks=[.15,.20,.25])
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=.65)
    if label!="c":
        ax.tick_params(labelleft=False,length=2.5)
    fits = frontier(data)
    cx,ry = map(list, zip(*fits))
    ax.step([v/1000 for v in cx]+[max_x],ry+[ry[-1]],where="post", lw=1.30,
            color="#627D88",zorder=2)
    for policy,(marker,color) in POLICIES.items():
        for chosen in (False,True):
            vals=[r for r in data if r["policy"]==policy and r["on_joint_frontier"] is chosen]
            if vals:
                sizes={"A6":28,"A4-cov":43,"A4-diag":52,"Equal":29}
                ax.scatter([r["incremental_A_usd"]/1000 for r in vals],[r["risk"] for r in vals],
                           marker=marker,s=sizes[policy],
                           facecolors=color if policy=="Equal" or (chosen and policy=="A6") else "none",
                           edgecolors=None if policy=="Equal" else color,linewidths=.9,
                           alpha=1 if chosen else .48,zorder=4)
    focus = next(r for r in data if r["policy"]=="A6" and r["budget_packets"]==4)
    ax.annotate("A6 · 4", (focus["incremental_A_usd"]/1000,focus["risk"]),
                xytext=(-5,-8),textcoords="offset points",ha="right",va="top",fontsize=7.5,color=TEAL)
    if label == "c":
        ax.set_ylabel("Mode 1 decision risk",fontsize=7.8,labelpad=4)
        for budget, off in ((16,(5,7)),(32,(-5,14))):
            best = next(r for r in data if r["policy"]=="A4-diag" and r["budget_packets"]==budget)
            ax.annotate(str(budget),(best["incremental_A_usd"]/1000,best["risk"]),
                        xytext=off,textcoords="offset points",ha="left" if budget==16 else "right",va="bottom",
                        fontsize=7.4,color=OCHRE)
    else:
        later=[r for r in data if r["policy"]=="A6" and r["budget_packets"] in (8,16,32)]
        require(len({r["incremental_A_usd"] for r in later})==1, "Three budgets no longer share A6 cost")
        ax.text(.05,.28,"A6 at 8, 16, 32\nshares one cost",transform=ax.transAxes,
                fontsize=7.5,va="center",color=MUTED,linespacing=1.15)
    return ax


def draw_s2(data,audit_scripts):
    fig=figure(147)
    a=s2_paired(fig,data["paired"])
    s2_units(fig,data)
    rule(fig,4,81.8,176,81.8,color=GRID,lw=.75)
    text(fig,13,78.65,"I-calibrated log-module score · shared risk scale",7.5,MUTED)
    ax=[]
    for x,letter,m,end,ticks in zip((13,70,127),"cde",MODALITIES,(4.65,40.,49.5),
                                    ([0,1,2,3,4],[0,10,20,30,40],[0,15,30,45]),strict=True):
        ax.append(risk_panel(fig,x,letter,m,[r for r in data["points"] if r["modality"]==m],end,ticks))
    text(fig,94,14.4,"Modeled incremental acquisition cost (US$ thousands; different x-axis ranges)",
         8,ha="center")
    marks=[Line2D([],[],ls="",marker=mark,color=c,mfc=c if q in ("A6","Equal") else "none",ms=5,label=q)
           for q,(mark,c) in POLICIES.items()]
    marks.append(Line2D([],[],color="#627D88",lw=1.35,label="Best evaluated risk within cost cap"))
    fig.legend(handles=marks,loc="center",bbox_to_anchor=(.5,9.3/147),ncol=5,frameon=False,
               fontsize=7.5,handlelength=1.3,handletextpad=.4,columnspacing=1.55)
    text(fig,90,4.2,"At a modeled $3k cap: arrayed → A4-diag at 16 packets   ·   targeted and pooled → pilot only",
         7.7,INK,ha="center",fontweight="bold")
    export(fig,"S2",[a,*ax],[["c","d","e"]],audit_scripts)


def rank_color(row):
    if row["locked_rank"]<=3:
        return PLUM
    if row["actual_rank"]<=3:
        return TEAL
    return QUIET


def draw_braid(fig,rows):
    title(fig,4,131,"a","The top three do not carry over")
    text(fig,15,122.5,"8 h prediction",8,PLUM,fontweight="bold",ha="center")
    text(fig,15,118.5,"Frozen B7/B9",7.5,MUTED,ha="center")
    text(fig,64.8,122.5,"48 h observed",8,TEAL,fontweight="bold",ha="center")
    text(fig,64.8,118.5,"Equal-donor mean",7.5,MUTED,ha="center")
    a=axis(fig,24,55,33,60)
    a.set_label("a")
    a.set(xlim=(0,1),ylim=(9.5,.5))
    a.set_axis_off()
    for x,fc in ((0,"#F0E8F1"),(1,"#E5F1ED")):
        a.add_patch(Rectangle((x-.065,.51),.13,2.98,lw=0,fc=fc,clip_on=False,zorder=0))
    for row in sorted(rows,key=lambda r:r["locked_rank"]<=3 or r["actual_rank"]<=3):
        start,end=row["locked_rank"],row["actual_rank"]
        salient=min(start,end)<=3
        color=rank_color(row)
        path=MplPath([(0,start),(.34,start),(.66,end),(1,end)],
                     [MplPath.MOVETO]+[MplPath.CURVE4]*3)
        a.add_patch(PathPatch(path,fc="none",ec="white",lw=2.65 if salient else 1.65,zorder=2 if salient else 1))
        a.add_patch(PathPatch(path,fc="none",ec=color,alpha=.98 if salient else .57,
                              lw=1.5 if salient else .83,zorder=2.1 if salient else 1.1))
        a.scatter([0,1],[start,end],color=color,s=15 if salient else 9,
                  lw=.5,edgecolors="white",clip_on=False,zorder=4)
        a.text(-.14,start,row["target"],ha="right",va="center",fontsize=7.8,
               color=color if start<=3 else INK,fontweight="bold" if start<=3 else "normal")
        a.text(-.60,start,str(start),ha="left",va="center",fontsize=7.5,color=MUTED)
        a.text(1.14,end,row["target"],ha="left",va="center",fontsize=7.8,
               color=color if end<=3 else INK,fontweight="bold" if end<=3 else "normal")
    text(fig,40.5,51.0,"0/3 overlap in the top three",8.5,TEAL,fontweight="bold",ha="center")
    return a


DONOR_MARKS = {"D":"v","E":"^","H":"X"}


def draw_tact_effects(fig,rows):
    title(fig,80,131,"b","Signed effects and threshold calls")
    text(fig,91,122.5,"Treatment minus NTC (θ)",8.3,BLUE,fontweight="bold")
    text(fig,166.8,122.5,"Holm test",8.2,BLUE,fontweight="bold",ha="center")
    text(fig,166.8,118.2,"b = −θ vs 0.50",7.5,MUTED,ha="center")
    b=axis(fig,91,55,64,60)
    b.set_label("b")
    b.set(xlim=(-.123,.469),ylim=(9.5,.5),xticks=[-.1,0,.1,.2,.3,.4],yticks=[])
    b.spines["left"].set_visible(False)
    b.set_axisbelow(True)
    b.grid(axis="x",color=GRID,lw=.55)
    b.axvline(0,color=QUIET,lw=.75)
    for r in rows:
        y=r["locked_rank"]
        if y%2:
            b.axhspan(y-.5,y+.5,fc="#F0F5F4",zorder=0)
        label=r["target"]+("*" if r["out_of_training"] else "")
        b.text(-.031,y,label,transform=b.get_yaxis_transform(),ha="right",va="center",
               fontsize=7.8,color=INK)
        vals=r["donors"]
        b.hlines(y+.02,min(vals.values()),max(vals.values()),color="#869999",lw=.85,zorder=2)
        b.scatter(r["theta"],y+.02,marker="o",color=TEAL,s=22,edgecolors="white",lw=.45,zorder=4)
        for d,off in zip("DEH",(.15,.29,.42),strict=True):
            b.scatter(vals[d],y+off,marker=DONOR_MARKS[d],s=13,color=QUIET,linewidths=.32,
                      edgecolors="white",zorder=4)
        b.scatter(r["B1"],y-.34,marker="s",s=16,facecolor="white",edgecolors=QUIET,lw=.8,zorder=3)
        b.scatter(r["B7_B9"],y-.19,marker="D",s=18,facecolor="white",edgecolors=PLUM,lw=.9,zorder=3)
        below=r["status"]=="confirmed_below"
        b.text(1.185,y,"Below" if below else "Unresolved",transform=b.get_yaxis_transform(),ha="center",
               va="center",fontsize=7.6,color=TEAL if below else MUTED,fontweight="bold" if below else "normal")
    text(fig,123,44.2,"Signed IL2–STAT5 score (θ)",8.1,ha="center")
    return b


def draw_donor_geometry(fig,rho):
    title(fig,4,41.8,"c","Donors reorder the targets")
    text(fig,4,35.8,"Spearman ρ across nine targets",7.6,MUTED)
    triangle=axis(fig,5,4.5,68,28)
    triangle.set_label("c")
    triangle.set(xlim=(0,68),ylim=(0,28))
    triangle.set_axis_off()
    vertices={"D": (34,23),"E": (8,6),"H":(60,6)}
    labels={"DE":(15,18.4), "DH":(53,18.4), "EH":(34,1.6)}
    for pair,val in rho.items():
        start,end = map(np.array,(vertices[pair[0]],vertices[pair[1]]))
        vec=end-start
        u=vec/np.linalg.norm(vec)
        points=np.stack([start+4*u,end-4*u])
        negative=val<0
        triangle.plot(points[:,0],points[:,1],c=PLUM if negative else TEAL,
                      ls="--" if negative else "-",lw=.9+1.8*abs(val),zorder=2)
        triangle.text(*labels[pair],f"{val:+.3f}".replace("-","−"),
                      color=PLUM if negative else TEAL,fontsize=8.4,va="center",ha="center")
    for d,(x,y) in vertices.items():
        triangle.scatter(x,y,marker=DONOR_MARKS[d],s=26,color=QUIET,zorder=3)
        triangle.text(x,y+3.1,d,fontsize=8.3,ha="center",va="center",color=INK,fontweight="bold")
    return triangle


def draw_s3(data,audit_scripts):
    fig=figure(137)
    rows=sorted(data["locked_summary"]["rows"],key=lambda r:r["locked_rank"])
    a=draw_braid(fig,rows)
    b=draw_tact_effects(fig,rows)
    c=draw_donor_geometry(fig,data["rho_by_donor_pair"])
    rule(fig,79,40,175,40,lw=.7,color=GRID)
    keys=[("B1 · 8 h source","s",QUIET,False),("B7/B9 · calibrated","D",PLUM,False),
          ("48 h mean","o",TEAL,True)]
    keys += [(f"Donor {d}",m,QUIET,True) for d,m in DONOR_MARKS.items()]
    handles=[Line2D([],[],ls="",marker=m,color=k,mfc=k if solid else "white",ms=4.8,label=name)
             for name,m,k,solid in keys]
    fig.legend(handles=handles,loc="center left",bbox_to_anchor=(79/180,32/137),
               ncol=3,frameon=False,fontsize=7.5,handlelength=.8,handletextpad=.4,
               columnspacing=1.4,borderaxespad=0,labelspacing=.68)
    text(fig,79,23.1,"Observed lines span the three donor values.",7.6,MUTED)
    text(fig,79,17.5,"* Two or three source features outside the training range.",7.6,MUTED)
    text(fig,79,10.8,"2 below · 7 unresolved",8.4,TEAL,fontweight="bold")
    text(fig,79,5.9,"18 one-sided tests · Holm adjusted · 3 donors",7.6,MUTED)
    export(fig,"S3",[a,b,c],[["a","b"]],audit_scripts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure",choices=["S2","S3","both"],default="both")
    parser.add_argument("--refresh-source", type=Path, metavar="PROJECT_ROOT")
    parser.add_argument("--audit-scripts", type=Path)
    args=parser.parse_args()
    for label, extract, draw in (("S2",extract_s2,draw_s2),("S3",extract_s3,draw_s3)):
        if args.figure not in (label,"both"):
            continue
        directory=HERE/label
        directory.mkdir(exist_ok=True)
        source=directory/"figure_source.json"
        if args.refresh_source:
            data=extract(args.refresh_source)
            source.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        else:
            data=json.loads(source.read_text(encoding="utf-8"))
        draw(data,args.audit_scripts)


if __name__=="__main__":
    main()
