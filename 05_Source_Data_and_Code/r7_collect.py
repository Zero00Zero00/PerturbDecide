
"""Audit and collect all fixed and alternate R7 replays into submission source tables."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from r7_prepare import SPEC, sha, to_json
from r7_score import BUDGETS, PATH_KEYS, TIES, write_csv

def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))

def key_index(a,f,t):
    return PATH_KEYS.index((a,f,t))

def verify_evidence(path):
    with np.load(path/"evidence.npz",allow_pickle=False) as z:
        actions=z["actions"][...,z["eligible"]]
        q=z["q_R"]
        accepted=z["valid"]
        matrix=z["shared_paired_R"][:,z["eligible"]]
        weights=z["weights"]
        assert np.array_equal((weights@np.isfinite(matrix).astype(int)>=2).all(axis=1),accepted)
        truth=np.stack((q,1-q,np.full(q.shape,.25)))
        truth[:,~accepted]=np.nan
        expected=truth[actions[...,None,:],np.arange(len(q))[None,:,None],np.arange(q.shape[1])].mean(axis=-1)
        np.testing.assert_allclose(z["risks"],expected,rtol=0,atol=3e-15,equal_nan=True)
        spent=z["spent"]
        for p in range(len(PATH_KEYS)):
            assert (np.diff(spent[p])>=0).all()
        data=expected.copy()
        data[spent[:,None,:].repeat(2,axis=1)!=BUDGETS]=np.nan
        data=np.concatenate((data,data[:,:,1:].mean(axis=2,keepdims=True)),axis=2)
        lookup=dict(zip(z["contrast_names"].tolist(),z["contrast_arrays"]))
        for a in range(2):
            for c in range(2):
                for t,tie in enumerate(TIES):
                    d=data[key_index(a,1,t),c]-data[key_index(a,0,t),c]
                    np.testing.assert_allclose(lookup[f"D_{tie}_{a}{c}"],d,rtol=0,atol=3e-15,equal_nan=True)
        counts=Counter()
        for row in read(path/"transitions.csv"):
            ident=tuple(row[k] for k in ("mode","from_path","to_path","from_classifier","to_classifier","budget"))
            counts[ident]+=int(row["count"])
        assert all(v==q.shape[1] for v in counts.values()) and len(counts)==120
        for row in read(path/"contrasts.csv"):
            index=(*map(str,BUDGETS),"mean").index(row["budget"])
            vals=lookup[row["measure"]][index]
            assert int(row["n_draws"])==accepted[1:].sum()
            if row["estimate"]:
                assert abs(float(row["estimate"])-vals[0])<3e-15
            else:
                assert not np.isfinite(vals[0])
            if row["lo"]:
                np.testing.assert_allclose([float(row["lo"]),float(row["hi"])],np.quantile(vals[1:][accepted[1:]],[.025,.975]),rtol=0,atol=3e-15)
        return dict(valid_draws=int(accepted[1:].sum()),eligibility=int(z["eligible"].sum()))

def collect(work, dest):
    into=work/"results"
    dest.mkdir(parents=True,exist_ok=True)
    fields=["D_roster_00","D_roster_01","D_roster_10","D_roster_11","D_variance_00","D_variance_01",
            "D_variance_10","D_variance_11","scale_delta_roster","scale_delta_variance",
            "terminal_average_roster","path_average_roster","scale_interaction_roster"]
    all_contrasts,all_traces,ledger=[],[],[]
    orig,summaries={},{}
    for name in SPEC["screens"]:
        seen_splits=set()
        for kind,seed in [("original",None),*[(k,s) for k in ("queue","split") for s in SPEC[k+"_seeds"]]]:
            f=into/name/("original" if kind=="original" else f"{kind}_{seed}")
            status=f/"status.json"
            if status.exists():
                stat=json.loads(status.read_text(encoding="utf-8"))
                assert (name,kind,seed)==(stat["screen"],stat["kind"],stat["seed"])
            else:
                prep=work/"prepared"/name/f"{kind}_{seed}"
                stat={"status":"execution_failed","reason":"missing_completed_status"}
                for d in (prep,f):
                    failure=d/"failure.txt"
                    if failure.exists():
                        stat["reason"]=failure.read_text(encoding="utf-8").splitlines()[-1]
                detail=prep/"failure_context.json"
                if detail.exists():
                    stat.update(json.loads(detail.read_text(encoding="utf-8")))
            summary={"screen":name,"kind":kind,"seed":seed,"status":stat["status"],
                     "reason":stat.get("reason",""),"nominated":stat.get("nominated",96),
                     "fit_targets":stat.get("fit_targets",len(stat["nominated_targets"]) if "nominated_targets" in stat else None),
                     "pilot_tasks":stat.get("pilot_tasks",stat.get("I_pilot_tasks")),"verified_tasks":stat.get("verified_tasks"),
                     "valid_draws":stat.get("valid_draws"),"selected_scale":stat.get("pilot_chosen_scale"),
                     "point_reversal_both_ties":None,"interval_reversal_both_ties":None,
                     **dict.fromkeys(fields)}
            if kind!="queue" and "split" in stat:
                partition=tuple(tuple(sorted(v)) for v in stat["split"].values())
                assert partition not in seen_splits,(name,seed)
                seen_splits.add(partition)
            if "K562_repeat" in stat and stat["K562_repeat"] and stat["status"] in ("complete","partial_budget"):
                summary["point_reversal_both_ties"]=stat["K562_repeat"]["point_reversal"]
                summary["interval_reversal_both_ties"]=stat["K562_repeat"]["interval_reversal"]
            if (f/"contrasts.csv").is_file():
                verified=verify_evidence(f)
                assert verified["valid_draws"]==summary["valid_draws"]
                assert verified["eligibility"]==summary["verified_tasks"]
                rows=read(f/"contrasts.csv")
                all_contrasts.extend(rows)
                means={row["measure"]:row for row in rows if row["budget"]=="mean"}
                summary.update({m:float(means[m]["estimate"]) if means[m]["estimate"] else None for m in fields})
                with gzip.open(f/"paths.json.gz","rt",encoding="utf-8") as handle:
                    trace=json.load(handle)
                for i,events in enumerate(trace["paths"]):
                    a,on,tie=PATH_KEYS[i]
                    all_traces.append({
                        "screen":name,"kind":kind,"seed":seed,"path":i,"acquisition_scale":trace["scales"][a],
                        "floor":on,"tie":TIES[tie],"n_rounds":len(events),
                        "exact_tie_rounds":sum(e["exact_ties"]>1 for e in events),
                        "unrestricted_exact_tie_rounds":sum(e["unrestricted_exact_ties"]>1 for e in events),
                        "near_tie_rounds":sum(e["near_ties"]>1 for e in events),
                        "different_choice_tie_rules":sum(e["roster_choice"]!=e["variance_choice"] for e in events),
                        "floor_triggered":sum(e["floor_triggered"] for e in events),
                        "floor_changed_choice":sum(e["floor_changed_choice"] for e in events),
                        "ntc_packets":sum(e["choice"]=="__ntc__" for e in events),
                        "control_exhausted_rounds":sum(e["control_exhausted"] for e in events),
                    })
                if kind=="original":
                    branches={}
                    for a,b in ((0,2),(4,6),(0,4),(2,6)):
                        first=next((j for j,(x,y) in enumerate(zip(trace["paths"][a],trace["paths"][b]))
                                    if x["selection_rows"]!=y["selection_rows"]),None)
                        branches[f"{a}-{b}"]=None if first is None else [
                            first+1,trace["paths"][a][first]["choice"],trace["paths"][b][first]["choice"]]
                    orig[name]={"status":stat["status"],"parity":stat["parity"],"reversal":stat["K562_repeat"],
                                "n_tasks":stat["verified_tasks"],"n_draws":stat["valid_draws"],"means":means,
                                "branches":branches}
            ledger.append(summary)
        for kind in ("queue","split"):
            jr=[x for x in ledger if x["screen"]==name and x["kind"]==kind]
            ready=[x for x in jr if all(x[k] is not None for k in ("D_roster_00","D_roster_11","D_variance_00","D_variance_11"))]
            summary={"planned":len(jr),"evaluable":len(ready),"status_counts":dict(Counter(r["status"] for r in jr)),
                     "reversed_point":sum(x["point_reversal_both_ties"] is True for x in jr) if name=="K562" else None,
                     "reversed_interval":sum(x["interval_reversal_both_ties"] is True for x in jr) if name=="K562" else None}
            for key in ("D_roster_00","D_roster_11","D_variance_00","D_variance_11","scale_delta_roster","scale_delta_variance"):
                v=[r[key] for r in ready]
                summary[key]={"positive":sum(i>0 for i in v),"negative":sum(i<0 for i in v),
                              "zero":sum(i==0 for i in v),
                              "quantiles":np.quantile(v,[0,.25,.5,.75,1]).tolist() if v else None}
            summaries[f"{name}_{kind}"]=summary
    assert len(ledger)==3*(1+8+6) and len(orig)==3
    write_csv(dest/"r7_scenario_ledger.csv",ledger)
    write_csv(dest/"r7_all_contrasts.csv",all_contrasts)
    write_csv(dest/"r7_round_summary.csv",all_traces)
    to_json(dest/"r7_summary.json",dict(original=orig,stability=summaries,
        protocol_sha256=sha(work/"r7_protocol.json"),scenario_status=dict(Counter(r["status"] for r in ledger))))
    for name,s in summaries.items():
        print(name,s["evaluable"],s["planned"],s["reversed_point"],s["reversed_interval"],s["status_counts"],flush=True)

if __name__=="__main__":
    collect(Path(sys.argv[1]),Path(sys.argv[2]))
