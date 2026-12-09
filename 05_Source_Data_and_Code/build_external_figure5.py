"""Build Figure 5 from reconciled Step 10.5 derived results and archived contrasts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from build_mode2_budget_figures import FLOOR, REFERENCES, ROOT, STYLES, export
from step3b_replogle_replay import positive_probability, reference_stats, risk_metrics

DATA = ROOT / "source_data"
PAIRS = DATA / "Figure5_paired_comparisons.csv"
TRANSITIONS = DATA / "Figure5_action_transitions.csv"
SCREENS = ("RPE1", "HepG2")
BUDGETS = (4, 8, 16, 32)
ACTIONS = ("Within", "Outside", "Defer")
COLORS = {"increase": "#A84E27", "decrease": "#186B83"}
SCREEN_COLORS = {"RPE1": "#A84E27", "HepG2": "#186B83"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def make_sources(reconstruction):
    receipt = json.loads(reconstruction.read_text(encoding="utf-8"))
    old = read_csv(DATA / "Figure4_5_Mode2_budget_source.csv")
    pairs, transitions, exclusion, components = [], [], [], []
    for screen in SCREENS:
        entry = receipt["screens"][screen.lower()]
        analysis = entry["analyses"]["SDI"]
        assert analysis["common_draws_complete"] == 399
        assert all(record["byte_identical"] for record in entry["parity"].values())
        n_tasks = len(analysis["H2_per_task"]) // len(BUDGETS)
        archived = {(r["series"], int(r["budget"])): r for r in old
                    if r["screen"] == screen and r["quantity"] == "floor_minus"}

        def pair_record(ref, budget, estimate, bounds, source):
            return dict(screen=screen, n_tasks=n_tasks, n_draws=399, comparator=ref,
                        budget=budget, estimate=estimate, ci95_low=float(bounds[0]),
                        ci95_high=float(bounds[1]), provenance=source)

        for ref in REFERENCES[:2]:
            record = next(r for r in analysis["paired_contrasts"]
                          if (r["policy"], r["baseline"]) == (FLOOR, ref))
            for r in record["by_budget"]:
                previous = archived[ref, r["budget"]]
                assert abs(float(previous["estimate"]) - r["delta"]) < 1e-12
                if ref == "Equal":
                    assert max(abs(float(previous[k]) - x) for k, x in
                               zip(("ci95_low", "ci95_high"), r["ci95"])) < 1e-12
                pairs.append(pair_record(ref, r["budget"], r["delta"], r["ci95"], "reconciled_R_draws"))
            pairs.append(pair_record(ref, "mean", record["mean_delta"], record["mean_ci95"],
                                     "reconciled_R_draws"))
        ref = REFERENCES[2]
        for budget in BUDGETS:
            p = archived[ref, budget]
            pairs.append(pair_record(ref, budget, float(p["estimate"]),
                                     [p["ci95_low"], p["ci95_high"]], "original_R_draws"))
        h1b = next(r for r in entry["hypotheses"] if r["hypothesis"] == "H1b")
        pairs.append(pair_record(ref, "mean", h1b["delta_mean_risk_B4_to_32"],
                                 [h1b["ci95_low"], h1b["ci95_high"]], "reconciled_H1b_archive"))
        for record in analysis["H2_decomposition"]:
            budget = record["budget"]
            assert sum(r["n"] for r in record["transition"]) == n_tasks
            assert abs(sum(r["contribution"] for r in record["transition"]) - record["delta"]) < 1e-12
            for t in record["transition"]:
                transitions.append(dict(screen=screen, budget=budget, n_tasks=n_tasks,
                                        action_A6=ACTIONS[t["A6_action"]],
                                        action_floor=ACTIONS[t["floor_action"]],
                                        n_transition=t["n"], contribution=t["contribution"],
                                        net_delta=record["delta"], ntc_A6=record["ntc_A6"],
                                        ntc_floor=record["ntc_floor"]))
            components.append(dict(screen=screen, budget=budget, n_tasks=n_tasks,
                                   **record["components"], net_delta=record["delta"]))
        for r in entry["exits"]:
            exclusion.append(dict(screen=screen, panel=r["panel"], target=r["target"],
                                  treatment_cells=r["treatment_cells"], treatment_blocks=len(r["treatment_blocks"]),
                                  ntc_cells=r["control_cells"], ntc_blocks=len(r["control_blocks"]),
                                  reason="pilot_treatment_cells_below_6"))
    write_csv(PAIRS, pairs)
    write_csv(TRANSITIONS, transitions)
    write_csv(DATA / "Table_S13_HepG2_pilot_exits.csv", exclusion)
    write_csv(DATA / "Table_S14_floor_risk_components.csv", components)

    # Keep the shared budget archive consistent with the updated Figure 5 source.
    by_key = {(r["screen"], r["comparator"], r["budget"]):r for r in pairs}
    for row in old:
        key = (row["screen"], row["series"], int(row["budget"]))
        if row["quantity"] == "floor_minus" and key in by_key and row["series"] == "B0":
            pair = by_key[key]
            row.update(ci95_low=pair["ci95_low"], ci95_high=pair["ci95_high"],
                       provenance=pair["provenance"])
    write_csv(DATA / "Figure4_5_Mode2_budget_source.csv", old)


def heading(ax, label, title):
    ax.text(-0.27, 1.10, label, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom")
    ax.set_title(title, loc="left", pad=7, fontweight="semibold")


def contrast(ax, data, screen, label):
    heading(ax, label, f"{screen} | {data[0]['n_tasks']} tasks")
    ax.axhline(0, color="#56606C", lw=0.65)
    ax.axvspan(3.63, 4.39, color="#F0F3F6", lw=0)
    for offset, ref in zip((-0.19, 0, 0.19), REFERENCES):
        color, marker, *_ = STYLES[ref]
        for i, budget in enumerate((*BUDGETS, "mean")):
            item = next(r for r in data if r["budget"] == str(budget) and r["comparator"] == ref)
            x = i + offset
            y, lo, hi = (float(item[k]) for k in ("estimate", "ci95_low", "ci95_high"))
            # A percentile interval can exclude its point estimate in a discrete replay.
            ax.vlines(x, lo, hi, color=color, linewidth=1.05)
            ax.hlines((lo, hi), x - 0.046, x + 0.046, color=color, linewidth=0.8)
            ax.scatter(x, y, marker=marker, color=color, s=14, linewidths=0.25, zorder=4)
    ax.set(ylim=(-0.154, 0.120), xlim=(-0.42, 4.42), xlabel="Added eight-cell packets",
           xticks=range(5), xticklabels=[*BUDGETS, "Mean"], ylabel="Risk difference")
    ax.set_yticks([-0.15, -0.10, -0.05, 0, 0.05, 0.10])


def action_panel(ax, data, screen, budget, label):
    meta = data[0]
    heading(ax, label, f"{screen} | {budget} packets")
    comparisons = [(a, b) for a in ACTIONS for b in ACTIONS if a != b]
    net = float(meta["net_delta"])
    ax.text(1, 1.07, f"Net {net:+.3f}", transform=ax.transAxes, ha="right", va="bottom",
            color=COLORS["increase" if net > 0 else "decrease"])
    ax.axvline(0, lw=0.65, color="#56606C", zorder=1)
    for i, (a, b) in enumerate(comparisons):
        item = next(r for r in data if (r["action_A6"], r["action_floor"]) == (a, b))
        val, n = float(item["contribution"]), int(item["n_transition"])
        color = COLORS["increase" if val > 0 else "decrease"]
        if n:
            ax.barh(i, val, height=0.54, color=color, zorder=2)
        pad = 0.0017
        ax.text(val + (pad if val >= 0 else -pad), i, str(n),
                ha="left" if val >= 0 else "right", va="center",
                color="#151A22" if n else "#6A737E", fontsize=6.5)
    ax.set(xlim=(-0.046, 0.056), ylim=(5.65, -0.65),
           yticks=range(6), yticklabels=[f"{a} → {b}" for a, b in comparisons],
           xlabel="Contribution to risk difference")
    ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
    ax.tick_params(axis="y", length=0, pad=3)


def trace_sources():
    lock = json.loads((DATA / "step10_5_algorithm_transport_lock.json").read_text(encoding="utf-8"))
    records = []
    for screen in SCREENS:
        path = DATA / f"step10_5_{screen.lower()}_joint_derived_state.npz"
        with np.load(path, allow_pickle=False) as state:
            s = {k[4:]:state[k] for k in state.files if k.startswith("SDI_")}
        r, v = reference_stats(s["R_matrix"], np.ones(s["R_matrix"].shape[0]))
        slots = {(p,int(b)):i for i,(p,b) in enumerate(zip(s["policy"],s["budget"]))}
        for budget in (8,16):
            base, floor = (slots[p,budget] for p in ("A6",FLOOR))
            for i,(module,target) in enumerate(s["tasks"]):
                row = dict(screen=screen,budget=budget,module=module,target=target,tau=s["tau"][base,i],
                           reference_mean=r[i],reference_variance=v[i])
                for label,idx in (("A6",base),("floor",floor)):
                    t,c,tv,cv=s["components"][idx,i]
                    values = dict(treatment_mean=t,control_mean=c,treatment_variance=tv,control_variance=cv,
                                  effect=t-c,se=np.sqrt(tv+cv),
                                  outside_probability=float(positive_probability(t-c,tv+cv,row["tau"])),
                                  action=ACTIONS[s["action"][idx,i]],
                                  reference_loss=float(risk_metrics(s["prediction"][idx,i:i+1],
                                     s["action"][idx,i:i+1],s["tau"][idx,i:i+1],r[i:i+1],v[i:i+1],
                                     lock["replay"],lock["verification"])["risk"][0]),
                                  added_ntc_cells=int(s["ntc_cells"][idx]))
                    row.update({f"{label}_{k}":v for k,v in values.items()})
                row["loss_difference"]=row["floor_reference_loss"]-row["A6_reference_loss"]
                records.append(row)
    write_csv(DATA/"Figure5_task_state_B8_B16.csv",records)
    return records


def component_panel(ax):
    ax.set_title("a   Fitted-state point contributions at eight packets",loc="left",fontweight="bold")
    rows=[r for r in read_csv(DATA/"Table_S14_floor_risk_components.csv") if r["budget"]=="8"]
    fields=["T_mean","C_mean","T_var","C_var","net_delta"]
    ax.axhline(0,color="#56606C",lw=.65)
    for i,screen in enumerate(SCREENS):
        r=next(x for x in rows if x["screen"]==screen)
        x=np.arange(5)+(.17 if i else -.17)
        values=[float(r[k]) for k in fields]
        ax.bar(x[:4],values[:4],width=.28,color=SCREEN_COLORS[screen],label=screen)
        ax.scatter(x[4],values[4],color=SCREEN_COLORS[screen],marker="D",s=24)
    ax.set(xticks=range(5), xticklabels=["Treatment mean","NTC mean","Treatment variance","NTC variance","Net"],
           ylabel="Risk contribution", ylim=(-.058,.054))
    ax.legend(loc="upper left",ncol=2,frameon=False)


def floor_panel(ax):
    heading(ax, "c", "Floor effect at scale 0.35")
    ax.axhline(0, color="#56606C", lw=.65)
    for offset, screen in zip((-.12, .12), SCREENS):
        rows = read_csv(DATA / f"{screen.lower()}_contrasts.csv")
        color = SCREEN_COLORS[screen]
        for x, budget in enumerate((*BUDGETS, "mean")):
            row = next(r for r in rows if r["specification"] == "original"
                       and r["comparator"] == "A6" and r["budget"] == str(budget))
            ax.vlines(x+offset, float(row["lo"]), float(row["hi"]), color=color, lw=1)
            ax.scatter(x+offset, float(row["estimate"]), color=color, s=15, zorder=3)
    ax.axvspan(3.65, 4.4, color="#F0F3F6", lw=0, zorder=0)
    ax.set(xlim=(-.4, 4.4), xticks=range(5), xticklabels=[*BUDGETS, "Mean"],
           xlabel="Added eight-cell packets", ylabel="Risk difference")


def k562_scale_panel(ax, summary):
    r7 = DATA / "R7"
    original = [row for row in read_csv(r7 / "r7_all_contrasts.csv")
                if row["screen"] == "K562" and row["kind"] == "original" and row["budget"] == "mean"]
    estimates = {row["measure"]: tuple(float(row[key]) for key in ("estimate", "lo", "hi"))
                 for row in original}
    ax.set_title("d   K562 | Cross the acquisition and terminal scales",
                 loc="left", fontweight="bold", pad=8)
    ax.axhspan(-.43, 1.43, color="#EEEAF5", lw=0, zorder=0)
    ax.axvline(0, color="#56606C", lw=.65)
    for y, case in enumerate(("00", "01", "10", "11")):
        points = estimates[f"D_roster_{case}"]
        assert points == estimates[f"D_variance_{case}"]
        estimate, lo, hi = points
        color = "#65539A" if y < 2 else "#52606D"
        ax.hlines(y, lo, hi, color=color, lw=1)
        ax.scatter(estimate, y, color=color, marker="D" if case[1] == "1" else "o",
                   s=23, zorder=3)
    ax.set(xlim=(-.019, .020), ylim=(3.55, -.58),
           xticks=[-.015, -.005, 0, .005, .015], yticks=range(4),
           yticklabels=["0.50 / 0.50", "0.50 / 1.00", "1.00 / 0.50", "1.00 / 1.00"],
           ylabel="Acquisition / terminal scale", xlabel="Floor-on minus floor-off risk")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)

    ledger = [row for row in read_csv(r7 / "r7_scenario_ledger.csv") if row["screen"] == "K562"]
    fixed = [row for row in read_csv(r7 / "r9_fixed_path_cross_scoring.csv") if row["screen"] == "K562"]
    targets = json.loads((ROOT / "r7_protocol.json").read_text(encoding="utf-8"))["repeat_targets"]
    summary.set_axis_off()
    summary.set_title("Repeat tests | K562 sign changes", loc="left", fontweight="bold", pad=8)

    def label(x, y, message, **style):
        summary.text(x, y, message, transform=summary.transAxes, **style)

    label(.01, .83, "Scale change", weight="bold")
    label(.58, .83, "Queues", ha="center", weight="bold")
    label(.90, .83, "Re-splits", ha="center", weight="bold")
    summary.hlines([.77,.45,.15], .01, .99, color="#D6DADE", lw=.6, transform=summary.transAxes)
    label(.01, .63, "Both scales", fontsize=7.3)
    label(.01, .49, "Prespecified", color="#52606D", fontsize=6.8)
    label(.01, .31, "Terminal only", fontsize=7.3)
    label(.01, .19, "Exploratory, fixed paths", color="#52606D", fontsize=6.8)
    for x, kind in ((.58, "queue"), (.90, "split")):
        cases = [row for row in ledger if row["kind"] == kind]
        rescored = [row for row in fixed if row["kind"] == kind]
        hits = sum(row["point_reversal_both_ties"] == "True" for row in cases)
        fixed_hits = sum(row["path_0_reversal"] == "negative_to_positive" for row in rescored)
        target, _, planned = targets[kind]
        assert len(cases) == len(rescored) == planned
        label(x, .63, f"{hits}/{planned}", ha="center")
        label(x, .49, f"Target {target}/{planned}", ha="center", color="#52606D", fontsize=6.8)
        label(x, .31, f"{fixed_hits}/{planned}", ha="center")
    label(.01, .015, "Negative to positive | Tables S18, S19",
          color="#52606D", fontsize=6.8)


def sensitivity_panel(ax, pooled):
    ax.set_title("e   Change both scales to 1", loc="left", fontweight="bold", pad=8)
    pooled.set_title("Pool reference cells with fixed calls", loc="left", fontweight="bold", pad=8)
    for panel in (ax, pooled):
        panel.axvline(0, color="#56606C", lw=.65)
        panel.set(xlim=(-.027,.028), xticks=[-.02, -.01, 0, .01, .02],
                  ylim=(-.48,1.48), yticks=[1,0], yticklabels=["RPE1", "HepG2"])
        panel.tick_params(axis="y", length=0, pad=4)
        panel.spines["left"].set_visible(False)

    def dot(panel, values, y, color, marker):
        point, lo, hi = values
        panel.hlines(y, lo, hi, color=color, lw=.95)
        panel.scatter(point, y, color=color, marker=marker, s=21, linewidths=.65, zorder=4)

    for y, screen in zip((1,0), SCREENS):
        rows = read_csv(DATA / f"{screen.lower()}_contrasts.csv")
        means = {row["specification"]: tuple(float(row[k]) for k in ("estimate", "lo", "hi"))
                 for row in rows if row["comparator"] == "A6" and row["budget"] == "mean"}
        old, new = means["original"], means["scale_1"]
        color = SCREEN_COLORS[screen]
        ax.plot([old[0],new[0]], [y+.13,y-.13], color=color, alpha=.65, lw=.85)
        dot(ax, old, y+.13, color, "o")
        dot(ax, new, y-.13, color, "D")
        dot(pooled, means["pooled_R"], y, color, "s")


def transition_matrix(ax, data, screen, label):
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.colors import LinearSegmentedColormap

    heading(ax,label,f"{screen} | eight packets")
    colors=LinearSegmentedColormap.from_list("risk",["#91c5d1","#fbfcfd","#ecad8b"])
    values=np.zeros((3,3))
    for row in data:
        i,j=(ACTIONS.index(row[k]) for k in ("action_A6","action_floor"))
        values[i,j]=float(row["contribution"])
        n=int(row["n_transition"])
        contribution = values[i,j]
        if contribution == 0:
            value_label = "0"
        elif abs(contribution) < .00005:
            value_label = f"{contribution:+.1e}"
        else:
            value_label = f"{contribution:+.4f}"
        ax.text(j,i,f"{n}\n{value_label}" if n else "0",ha="center",va="center",fontsize=7)
    ax.imshow(values,cmap=colors,norm=TwoSlopeNorm(0,-.05,.05),aspect="auto",interpolation="nearest")
    ax.set(xticks=range(3),yticks=range(3),xticklabels=ACTIONS,yticklabels=ACTIONS,
           xlabel="Action with floor",ylabel="Action under A6")
    ax.set_xticks([.5,1.5],minor=True)
    ax.set_yticks([.5,1.5],minor=True)
    ax.tick_params(which="both",length=0)
    ax.grid(which="minor",color="white",lw=1.3)
    ax.text(1,1.08,f"Net {float(data[0]['net_delta']):+.3f}",ha="right",va="bottom",
            transform=ax.transAxes,fontsize=7)
    for spine in ax.spines.values():
        spine.set_visible(False)


def task_panel(ax, trace, screen, label, before, after):
    candidates = [r for r in trace if r["screen"] == screen and r["budget"] == 8
                  and (r["A6_action"], r["floor_action"]) == (before, after)]
    direction = -1 if screen == "RPE1" else 1
    case = min(candidates, key=lambda r: (
        direction * round(r["loss_difference"], 12), r["module"], r["target"]
    ))
    heading(ax, label, f"{screen} | {case['module']} × {case['target']} at eight packets")
    tau = case["tau"]
    shrink = (4*tau)**2 / ((4*tau)**2 + case["reference_variance"])
    ref_mu = shrink * case["reference_mean"]
    ref_sd = np.sqrt(shrink * case["reference_variance"])
    ref_probability = float(positive_probability(ref_mu, ref_sd**2, tau))
    case.update(reference_posterior_mean=ref_mu, reference_posterior_se=ref_sd,
                reference_outside_probability=ref_probability)
    curves = [(case["A6_effect"], case["A6_se"], "#52606D", "-"),
              (case["floor_effect"], case["floor_se"], "#13599D", "-"),
              (ref_mu, ref_sd, "#167064", "--")]
    x = np.linspace(-.36,.28,560)
    ax.axvspan(-tau, tau, color="#E8EDF1", lw=0)
    for threshold in (-tau, tau):
        ax.axvline(threshold, color="#A4B0BC", linestyle=":", lw=.75)
    for mu, sd, color, style in curves:
        ax.plot(x, np.exp(-.5*((x-mu)/sd)**2)/(sd*np.sqrt(2*np.pi)), color=color, ls=style)
    ax.set(xlim=(x[0],x[-1]), xlabel="Treatment − NTC score", ylabel="Density")
    ax.text(.5,-.40,f"Effect margin ±{tau:.3f}  |  {before} → {after}\n"
            f"Working outside probability {case['A6_outside_probability']:.3f} → "
            f"{case['floor_outside_probability']:.3f}\n"
            f"Reference loss {case['A6_reference_loss']:.3f} → {case['floor_reference_loss']:.3f}",
            transform=ax.transAxes,ha="center",va="top",fontsize=7)

    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconstruction", type=Path, help="Regenerate the tables from a reconciled JSON receipt.")
    parser.add_argument("--alignment-dir", type=Path, help="Run the rendered alignment audit.")
    parser.add_argument("--figure-5-only", action="store_true", help="Export Figure 5 without rebuilding Figure 6 and Figure S5.")
    args = parser.parse_args()
    if args.reconstruction:
        make_sources(args.reconstruction)
    pair_data, action_data = read_csv(PAIRS), read_csv(TRANSITIONS)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.4, "axes.labelsize": 7, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "legend.fontsize": 7, "pdf.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "perturbdecide-figure5", "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(7.1, 6.95))
    gs = fig.add_gridspec(3,3,left=.15,right=.97,bottom=.125,top=.88,
                          wspace=.61,hspace=.79,height_ratios=[1,1.11,.82])
    top = [fig.add_subplot(gs[0,i]) for i in range(3)]
    handles=[Line2D([],[],color=STYLES[r][0],marker=STYLES[r][1],markersize=4,
                    linestyle="none",label=l) for r,l in zip(
                        REFERENCES,("Retain pilot actions","Equal","Same-floor precision"))]
    fig.legend(handles=handles,title="Floor-constrained A6 minus comparator",
               loc="upper center",bbox_to_anchor=(.53,.998),ncol=3)
    for i,screen in enumerate(SCREENS):
        contrast(top[i],[r for r in pair_data if r["screen"]==screen],screen,"ab"[i])
    floor_panel(top[2])
    top[2].set_ylim(-.066,.080)
    top[2].legend(handles=[Line2D([],[],color=SCREEN_COLORS[s],marker="o",ls="",label=s,markersize=3)
                          for s in SCREENS],loc="upper center",bbox_to_anchor=(.43,1),ncol=2,
                  handletextpad=.3,columnspacing=.65)
    middle = gs[1,:].subgridspec(1,2,width_ratios=[1.55,1],wspace=.44)
    k562_scale_panel(fig.add_subplot(middle[0,0]),fig.add_subplot(middle[0,1]))
    lower = gs[2,:].subgridspec(1,2,wspace=.42)
    sensitivity_panel(fig.add_subplot(lower[0,0]),fig.add_subplot(lower[0,1]))
    fig.text(.56,.052,"Four-budget mean risk difference (floor on minus floor off)",
             ha="center",fontsize=7)
    fig.legend(handles=[Line2D([],[],color="#52606D",marker=m,ls="",label=l,markersize=4)
                        for m,l in [("o","Original scale"),("D","Scale 1"),("s","Pooled reference")]],
               loc="lower center",bbox_to_anchor=(.56,.005),ncol=3)
    export(fig,5,args)
    if args.figure_5_only:
        return

    fig=plt.figure(figsize=(7.1,7.0))
    gs=fig.add_gridspec(3,2,left=.16,right=.97,bottom=.172,top=.943,hspace=.72,
                       wspace=.56,height_ratios=[.84,1,1])
    component_panel(fig.add_subplot(gs[0,:]))
    for i, screen in enumerate(SCREENS):
        data=[r for r in action_data if r["screen"]==screen and int(r["budget"])==8]
        transition_matrix(fig.add_subplot(gs[1,i]),data,screen,"bc"[i])
    trace=trace_sources()
    cases=[task_panel(fig.add_subplot(gs[2,0]),trace,"RPE1","d","Defer","Outside"),
           task_panel(fig.add_subplot(gs[2,1]),trace,"HepG2","e","Outside","Within")]
    fig.legend(handles=[Line2D([],[],color=color,ls=style,label=label) for color,style,label in
                         [("#52606D","-","A6 planning"),("#13599D","-","Floor planning"),
                          ("#167064","--","Held-out reference")]],
               loc="lower center",bbox_to_anchor=(.53,.006),ncol=3)
    (DATA/"Figure5_selected_task.json").write_text(json.dumps(cases[0],indent=2)+"\n",encoding="utf-8")
    (DATA/"Figure5_hepg2_selected_task.json").write_text(json.dumps(cases[1],indent=2)+"\n",encoding="utf-8")
    export(fig,6,args)
    fig, axes = plt.subplots(1,2,figsize=(7.10,2.72))
    fig.subplots_adjust(left=.16,right=.973,bottom=.24,top=.81,wspace=.55)
    for ax,screen,label in zip(axes,SCREENS,"ab"):
        data=[r for r in action_data if r["screen"]==screen and int(r["budget"])==16]
        action_panel(ax,data,screen,16,label)
    if args.alignment_dir:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        report = require_matplotlib_panel_alignment(fig, strict=True, require_panel_labels=True)
        (args.alignment_dir/"FigureS5.alignment.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    out=ROOT.parent/"04_Figures"/"Supplementary_Figure_S5"
    fig.savefig(out.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(out.with_suffix(".png"),dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()

