
"""Run the locked R7 floor, tie and operating-point factorial on prepared public screens."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import step3b_replogle_replay as core
from step3c_a6_guarded_diagnostic import priority_guarded
from r7_prepare import SPEC, rng_for, sha, to_json

BUDGETS=tuple(SPEC["budgets"])
TIES=("roster","variance")
PATH_KEYS=tuple((a,f,t) for a in range(2) for f in range(2) for t in range(2))
ACTIONS=("within","outside","defer")

class Ineligible(ValueError):
    """Prespecified screen-level eligibility condition."""

def load_state(path):
    doc=json.loads((path/"prepared.json").read_text(encoding="utf-8"))
    archive=path/"state.npz"
    assert sha(archive)==doc["state_sha256"]
    with np.load(archive,allow_pickle=False) as arrays:
        scores={key:arrays[f"score_{i}"] for i,key in enumerate(doc["scores"])}
        queue={key:arrays[f"queue_{i}"] for i,key in enumerate(doc["queue"])}
        fields={key:arrays[key] for key in ("A_rows","A_block","R_blocks","R_contrasts","R_weights")}
    for mod in doc["modules"]:
        for key in ("counts","means","cov","diag"):
            mod[key]=np.asarray(mod[key])
    assert len(doc["nominated_targets"])<=24
    return doc,scores,queue,fields

def pick(legal,primary,variance,secondary):
    if secondary:
        return max(legal,key=lambda arm:(primary[arm],variance[arm]))
    return max(legal,key=primary.__getitem__)

def threshold(counts):
    return math.ceil(math.sqrt(max(1,len(counts)-1))*float(np.median(counts[1:])))

def self_test():
    legal=["NTC","A","B"]
    assert pick(legal,{"NTC":0,"A":2,"B":1},{"NTC":9,"A":1,"B":2},True)=="A"
    for by_var,expected in ((False,"A"),(True,"B")):
        assert pick(legal,{"NTC":0,"A":2,"B":2},{"NTC":9,"A":1,"B":2},by_var)==expected
    assert pick(["NTC"],{"NTC":0,"A":2,"B":2},{"NTC":9,"A":1,"B":2},False)=="NTC"
    assert pick(["A","B"],{"NTC":0,"A":2,"B":2},{"NTC":9,"A":1,"B":2},False)=="A"
    cfg={"false_negative_cost":1,"false_positive_cost":1,"defer_cost":.25}
    np.testing.assert_array_equal(np.argmin(core.losses(np.array([0,.25,.3,.75,1]),cfg),axis=0),[0,0,2,1,1])
    assert threshold([12,12,12,12,12])==24

def play(modules, scores, rows, blocks, queues, cfg, scale, floor, variance_first):
    packet=cfg["packet_cells"]
    nodes,weights=np.polynomial.hermite.hermgauss(cfg["quadrature_nodes"])
    weights/=np.sqrt(np.pi)
    arms=list(dict.fromkeys(arm for m in modules for arm in m["arms"]))
    indices=[{a:j for j,a in enumerate(m["arms"])} for m in modules]
    count=[m["counts"].copy() for m in modules]
    means=[m["means"].copy() for m in modules]
    pos=dict.fromkeys(arms,0)
    frames, trace, purchases = [], [], []
    bundle=[]
    for budget in BUDGETS:
        while len(trace)<budget:
            legal=[arm for arm in arms if pos[arm]+packet<=len(queues[arm])]
            if not legal:
                break
            limits=[threshold(c) for c in count]
            bind=core.NTC in legal and any(c[0]<limit for c,limit in zip(count,limits))
            primary,variance={},{}
            for arm in legal:
                main=secondary=0.0
                for i,m in enumerate(modules):
                    j=indices[i].get(arm)
                    if j is not None:
                        g1,g2=priority_guarded(m,count[i],means[i],j,packet,"A6",scale,cfg,nodes,weights)
                        main+=g1
                        secondary+=g2
                primary[arm],variance[arm]=main,secondary
            active=[core.NTC] if floor and bind else legal
            unrestricted=pick(legal,primary,variance,variance_first)
            roster=pick(active,primary,variance,False)
            variance_winner=pick(active,primary,variance,True)
            chosen=variance_winner if variance_first else roster
            start=pos[chosen]
            picked=queues[chosen][start:start+packet]
            local=np.searchsorted(rows,picked)
            assert np.array_equal(rows[local],picked)
            composition=dict(sorted(Counter(blocks[local].tolist()).items()))
            for i,m in enumerate(modules):
                j=indices[i].get(chosen)
                if j is not None:
                    observed=scores[m["panel"]][local]
                    means[i][j]=(means[i][j]*count[i][j]+observed.sum())/(count[i][j]+packet)
                    count[i][j]+=packet
            pos[chosen]+=packet
            high=max(primary[a] for a in active)
            best_active=[a for a in active if primary[a]==high]
            best_unrestricted=max(primary.values())
            purchases.append({"module":"ALL_WT","arm":chosen,"cells_by_block":composition})
            bundle.append(picked.tolist())
            trace.append({
                "round":len(trace)+1,"legal":legal,"active":active,
                "scores":[[primary[a],variance[a]] for a in legal],"choice":chosen,
                "roster_choice":roster,"variance_choice":variance_winner,
                "unrestricted_choice":unrestricted,"exact_ties":len(best_active),
                "unrestricted_exact_ties":sum(x==best_unrestricted for x in primary.values()),
                "near_ties":sum(high-primary[a]<=SPEC["near_tie_tol"] for a in active),
                "below_floor_with_legal_control":bind,"floor_triggered":bool(floor and bind),
                "floor_changed_choice":bool(floor and bind and unrestricted!=chosen),
                "control_exhausted":core.NTC not in legal,"floor_limits":limits,
                "selection_rows":bundle[-1],"capture_counts":composition,
            })
        estimates=[core.estimate(u,c,m["cov"]) for m,c,u in zip(modules,count,means)]
        frames.append({"spent":len(trace),"mean":np.concatenate([v[0] for v in estimates]),
                       "variance":np.concatenate([v[1] for v in estimates]),
                       "arms_counts":[c.tolist() for c in count],"arms_means":[u.tolist() for u in means]})
    return frames,trace,purchases

def parity_check(doc, frames, purchases, actions, point, draws):
    source=Path(core.__file__).parent/"source_data"
    name=doc["screen"]
    path=source/("K562_operating_point_sensitivity.csv" if name=="K562" else f"{name.lower()}_contrasts.csv")
    with path.open(encoding="utf-8",newline="") as stream:
        expected=list(csv.DictReader(stream))
    ec,lc,hc=("delta","ci95_low","ci95_high") if name=="K562" else ("estimate","lo","hi")
    errors=[]
    for a,spec in enumerate(("original","s1" if name=="K562" else "scale_1")):
        snapshots=doc["historical_paths"]["original" if a==0 else "scale_1"]
        for f,t,policy in ((0,0,"A6"),(1,1,"A6-ntc-floor")):
            p=PATH_KEYS.index((a,f,t))
            for j,b in enumerate(BUDGETS):
                s=next(x for x in snapshots if x["policy"]==policy and x["budget_packets"]==b)
                assert s["spent_packets"]==frames[p][j]["spent"]
                assert s["purchases"]==purchases[p][:s["spent_packets"]],(a,f,t,b)
                np.testing.assert_array_equal(frames[p][j]["mean"],s["prediction"])
                np.testing.assert_array_equal(actions[p,a,j],s["action"])
        p,q=PATH_KEYS.index((a,1,1)),PATH_KEYS.index((a,0,0))
        delta=point[p,a]-point[q,a]
        dd=draws[p,a]-draws[q,a]
        for j,b in enumerate((*BUDGETS[1:],"mean")):
            d=delta[j+1] if b!="mean" else delta[1:].mean()
            vector=dd[j+1] if b!="mean" else dd[1:].mean(axis=0)
            assert np.isfinite(vector).sum()==SPEC["draws"]
            row=next(x for x in expected if (x["specification"],x["budget"],x["comparator"])==(spec,str(b),"A6"))
            values=[d,*core.interval(vector,.95)]
            errors.extend(abs(float(row[k])-v) for k,v in zip((ec,lc,hc),values))
    assert max(errors)<=SPEC["parity_tol"],max(errors)
    return {"archive":path.name,"paired_values":len(errors),"max_abs_error":max(errors),
            "historical_trajectories_and_actions_exact":True}

def write_csv(path,rows):
    assert rows
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(path, out, queue_seed):
    doc,scores,queues,x=load_state(path)
    split_seed=doc["seed"]
    name=doc["screen"]
    seed=queue_seed or split_seed
    kind="queue" if queue_seed else "split" if split_seed else "original"
    n_fit=len(doc["nominated_targets"])
    tasks=np.asarray(doc["tasks"])
    matrix=x["R_contrasts"]
    supported=np.isfinite(matrix).sum(axis=0)
    include=supported>=doc["minimum_R_blocks"]
    n=int(include.sum())
    audit={"screen":name,"kind":kind,"seed":seed,"nominated":96,"fit_targets":n_fit,
           "pilot_tasks":len(tasks),"verified_tasks":n,"split":doc["split"],
           "pilot_chosen_scale":doc["calibration"]["scale"],"status":"initial"}
    to_json(out/"start.json",audit)
    if n<SPEC["min_tasks"]:
        audit.update(status="not_evaluable",reason="fewer_than_72_reference_eligible_tasks")
        to_json(out/"status.json",audit)
        write_csv(out/"task_eligibility.csv",[dict(module=t[0],target=t[1],R_blocks=int(k),eligible=int(v))
                                               for t,k,v in zip(tasks,supported,include)])
        return
    if queue_seed:
        assert split_seed is None and queue_seed in SPEC["queue_seeds"]
        generator=rng_for(SimpleNamespace(screen=name,seed=queue_seed),"queue_reordering")
        queues={a:generator.permutation(rows) for a,rows in queues.items()}
    replay_cfg=doc["cfg"]
    scales=(SPEC["screens"][name]["scale"],1.0)
    assert scales[0]!=scales[1] and replay_cfg["budget_packets"]==list(BUDGETS)
    assert len(doc["modules"])*n_fit<=96
    tau=np.concatenate([np.repeat(m["tau"],len(m["arms"])-1) for m in doc["modules"]])
    weights=np.vstack([np.ones(len(x["R_blocks"]),dtype=int),x["R_weights"]])
    assert len(weights)==1+SPEC["draws"]
    r,v=core.reference_stats(matrix[:,include],weights)
    valid=np.isfinite(r).all(axis=1)
    assert valid[0]
    n_draws=int(valid[1:].sum())
    assert (weights.sum(axis=1)==len(x["R_blocks"])).all()
    valid_indices=np.where(valid)[0]
    t=tau[include]
    shrink=(4*t)**2/((4*t)**2+v)
    q=core.positive_probability(shrink*r,shrink*v,t)
    loss=core.losses(q,replay_cfg)
    loss[:,~valid,:]=np.nan

    frames, traces, purchases = [], [], []
    for a,f,s in PATH_KEYS:
        fr,tr,bu=play(doc["modules"],scores,x["A_rows"],x["A_block"],queues,replay_cfg,scales[a],f,s)
        frames.append(fr)
        traces.append(tr)
        purchases.append(bu)
    means=np.asarray([[b["mean"] for b in path_frames] for path_frames in frames])
    variance=np.asarray([[b["variance"] for b in path_frames] for path_frames in frames])
    probabilities=np.stack([core.positive_probability(means,variance*scale**2,tau) for scale in scales],axis=1)
    actions=np.argmin(core.losses(probabilities,replay_cfg),axis=0)
    np.testing.assert_array_equal(actions[:,0,0],np.broadcast_to(actions[0,0,0],actions[:,0,0].shape))
    np.testing.assert_array_equal(actions[:,1,0],np.broadcast_to(actions[0,1,0],actions[:,1,0].shape))
    assert np.array_equal(means[:,0],np.broadcast_to(means[0,0],means[:,0].shape))
    spent=np.asarray([[b["spent"] for b in path_frames] for path_frames in frames])
    risk_vectors=np.empty((8,2,5,1+SPEC["draws"]))
    point_tasks=np.empty((8,2,5,n))
    for p in range(8):
        for c in range(2):
            for j in range(5):
                a=actions[p,c,j,include]
                block=loss[a,:,np.arange(n)].T
                risk_vectors[p,c,j]=block.mean(axis=1)
                point_tasks[p,c,j]=block[0]
    parity={}
    if kind=="original":
        assert len(doc["historical_parity"])>=3 and n_draws==399
        parity=parity_check(doc,frames,purchases,actions,risk_vectors[...,0],risk_vectors[...,1:])
    if kind=="queue":
        assert n==SPEC["screens"][name]["tasks"] and n_draws==399
    status="complete" if (spent==BUDGETS).all() else "partial_budget"
    audit.update(status=status,valid_draws=n_draws,parity=parity)
    if status=="partial_budget":
        audit["reason"]="one_or_more_arms_failed_to_complete_a_budget"

    raw=risk_vectors.copy()
    # Exclude comparisons lacking equal realized budget. The unconstrained raw
    # terminal values remain in evidence.npz for every partial path.
    raw[spent[:,None,:].repeat(2,axis=1)!=BUDGETS]=np.nan
    raw=np.concatenate((raw,raw[:,:,1:].mean(axis=2,keepdims=True)),axis=2)
    measures={}
    for a in range(2):
        for c in range(2):
            for tie in range(2):
                p0=PATH_KEYS.index((a,0,tie))
                p1=PATH_KEYS.index((a,1,tie))
                measures[f"D_{TIES[tie]}_{a}{c}"]=raw[p1,c]-raw[p0,c]
    for a in range(2):
        for f in range(2):
            measures[f"T_{f}_{a}"]=raw[PATH_KEYS.index((a,f,1)),a]-raw[PATH_KEYS.index((a,f,0)),a]
        h=measures[f"H2_{a}"]=raw[PATH_KEYS.index((a,1,1)),a]-raw[PATH_KEYS.index((a,0,0)),a]
        total=measures[f"D_roster_{a}{a}"]+measures[f"T_1_{a}"]
        common=np.isfinite(total)&np.isfinite(h)
        np.testing.assert_allclose(h[common],total[common],rtol=0,atol=1e-14)
        total=measures[f"D_variance_{a}{a}"]+measures[f"T_0_{a}"]
        common=np.isfinite(total)&np.isfinite(h)
        np.testing.assert_allclose(h[common],total[common],rtol=0,atol=1e-14)
        measures[f"floor_tie_interaction_{a}"]=measures[f"D_variance_{a}{a}"]-measures[f"D_roster_{a}{a}"]
    measures["H2_scale_delta"]=measures["H2_1"]-measures["H2_0"]
    for tie in TIES:
        d00,d01,d10,d11=[measures[f"D_{tie}_{k}"] for k in ("00","01","10","11")]
        path0=measures[f"path_at_0_{tie}"]=d10-d00
        path1=measures[f"path_at_1_{tie}"]=d11-d01
        terminal0=measures[f"terminal_at_0_{tie}"]=d01-d00
        terminal1=measures[f"terminal_at_1_{tie}"]=d11-d10
        change=measures[f"scale_delta_{tie}"]=d11-d00
        measures[f"scale_interaction_{tie}"]=d11-d10-d01+d00
        avgpath=measures[f"path_average_{tie}"]=(path0+path1)/2
        avgterm=measures[f"terminal_average_{tie}"]=(terminal0+terminal1)/2
        np.testing.assert_allclose(avgpath+avgterm,change,atol=1e-14,equal_nan=True)

    base={"screen":name,"kind":kind,"seed":seed,"n_tasks":n,"n_draws":n_draws}
    rows=[]
    def report(values):
        if not np.isfinite(values[0]):
            return dict(estimate=None,lo=None,hi=None,status="not_evaluable")
        bounds=core.interval(values[1:],.95) if n_draws>=SPEC["min_valid_draws"] else None
        return dict(estimate=float(values[0]),lo=None if bounds is None else bounds[0],
                    hi=None if bounds is None else bounds[1],
                    status="point_only" if bounds is None else "unresolved" if bounds[0]<=0<=bounds[1] else "directional")
    for measure,arr in measures.items():
        for k,b in enumerate((*BUDGETS,"mean")):
            rows.append({**base,"measure":measure,"budget":b,**report(arr[k])})
    write_csv(out/"contrasts.csv",rows)
    write_csv(out/"risks.csv",[{**base,"floor":f,"tie":TIES[s],"acquisition_scale":scales[a],
                               "terminal_scale":scales[c],"budget":b,
                               "spent_packets":int(spent[p,k]) if k<5 else None,**report(raw[p,c,k])}
                              for p,(a,f,s) in enumerate(PATH_KEYS) for c in range(2)
                              for k,b in enumerate((*BUDGETS,"mean"))])
    combos=[]
    for a in range(2):
        for c in range(2):
            for s in range(2):
                combos.append(("floor",PATH_KEYS.index((a,0,s)),c,PATH_KEYS.index((a,1,s)),c))
    for s in range(2):
        for f in range(2):
            for k in range(2):
                combos.extend((
                    ("path",PATH_KEYS.index((0,f,s)),k,PATH_KEYS.index((1,f,s)),k),
                    ("terminal",PATH_KEYS.index((k,f,s)),0,PATH_KEYS.index((k,f,s)),1),
                ))
    transitions=[]
    for mode,p,c,p2,c2 in combos:
        for k,b in enumerate(BUDGETS):
            start,stop=actions[p,c,k,include],actions[p2,c2,k,include]
            effect=point_tasks[p2,c2,k]-point_tasks[p,c,k]
            total=0.0
            eligible=bool(spent[p,k]==b and spent[p2,k]==b)
            for i in range(3):
                for j in range(3):
                    mask=(start==i)&(stop==j)
                    d=float(effect[mask].sum()/n)
                    total+=d
                    transitions.append({**base,"mode":mode,"from_path":p,"to_path":p2,"from_classifier":c,
                                        "to_classifier":c2,"budget":b,"equal_budget":eligible,
                                        "from_action":ACTIONS[i],"to_action":ACTIONS[j],"count":int(mask.sum()),
                                        "reference_risk_contribution":d})
                    if i==j:
                        assert d==0.0
            assert abs(total-(risk_vectors[p2,c2,k,0]-risk_vectors[p,c,k,0]))<1e-14
    write_csv(out/"transitions.csv",transitions)

    audit["K562_repeat"]={
        "point_reversal":bool(all(np.isfinite(measures[f"D_{tie}_00"][-1,0]) and
                    measures[f"D_{tie}_00"][-1,0]<0<measures[f"D_{tie}_11"][-1,0] for tie in TIES)),
        "interval_reversal":bool(n_draws>=SPEC["min_valid_draws"] and all(
            np.isfinite(measures[f"D_{tie}_00"][-1,0]) and np.isfinite(measures[f"D_{tie}_11"][-1,0]) and
            core.interval(measures[f"D_{tie}_00"][-1,1:],.95)[1]<0<
            core.interval(measures[f"D_{tie}_11"][-1,1:],.95)[0] and
            core.interval(measures[f"scale_delta_{tie}"][-1,1:],.95)[0]>0 for tie in TIES))
    } if name=="K562" else None
    audit.update(state_sha256=doc["state_sha256"],protocol_sha256=sha(Path(__file__).with_name("r7_protocol.json")),
                 code_sha256=sha(Path(__file__)),valid_draw_indices=valid_indices.tolist(),
                 queue_sha256={key:hashlib.sha256(np.asarray(v,dtype="<i8").tobytes()).hexdigest()
                               for key,v in queues.items()})
    write_csv(out/"task_eligibility.csv",[dict(module=t[0],target=t[1],R_blocks=int(k),eligible=int(z))
                                           for t,k,z in zip(tasks,supported,include)])
    # Include every arm count/score and the candidate audit in an open, compressed format.
    with gzip.open(out/"paths.json.gz","wt",encoding="utf-8") as handle:
        json.dump({"keys":PATH_KEYS,"scales":scales,"budgets":BUDGETS,
                   "modules":[{k:m[k].tolist() if isinstance(m[k],np.ndarray) else m[k] for k in m}
                              for m in doc["modules"]],
                   "paths":traces,"budgets_state":[[{k:v for k,v in frame.items() if k not in {"mean","variance"}}
                                                   for frame in seq] for seq in frames]},handle,allow_nan=False)
    # Store all scored actions and paired reference weights. The draw vectors can
    # be remade for every contrast without opening any expression matrix.
    np.savez_compressed(out/"evidence.npz",tasks=tasks,eligible=include,tau=tau,budgets=BUDGETS,scales=scales,
                       mean=means,variance=variance,p=probabilities,actions=actions,spent=spent,
                       shared_paired_R=x["R_contrasts"],R_blocks=x["R_blocks"],weights=weights,valid=valid,
                       q_R=q,risks=risk_vectors,point_task_loss=point_tasks,contrast_names=list(measures),
                       contrast_arrays=np.stack(list(measures.values())),path_keys=PATH_KEYS)
    to_json(out/"status.json",audit)
    print(name,kind,seed,status,"tasks",n,"draws",n_draws,"parity",parity,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--queue-seed",type=int)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    self_test()
    if args.self_test:
        print("R7 synthetic tie, floor and terminal boundary checks passed",flush=True)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        summarize(args.prepared,args.out,args.queue_seed)
    except Exception:
        import traceback
        (args.out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise

if __name__=="__main__":
    main()
