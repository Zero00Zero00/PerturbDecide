
"""Recover and freeze the public replay state for R7 without changing the historical runner."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import h5py
import numpy as np
import scipy

import step3b_replogle_replay as core
import step10_k562_phase1_defense as phase
import step10_5_algorithm_transport as external

PROTOCOL = Path(__file__).with_name("r7_protocol.json")
SPEC = json.loads(PROTOCOL.read_bytes())
OLD_POLICIES = ("A6", "A6-ntc-floor")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib,"file_digest") else chunk_hash(stream)

def chunk_hash(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(8 * 1024**2), b""):
        digest.update(block)
    return digest.hexdigest()

def to_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def mark_epoch():
    return datetime.now(timezone.utc).isoformat()

def require_shape(screen, screen_spec):
    assert [len(screen.block_ids),len(screen.genes)] == screen_spec["shape"]
    assert len(screen.block_names) == sum(screen_spec["blocks"])

def remember_input(hold, screen, split, screen_spec):
    require_shape(screen,screen_spec)
    assert [len(v) for v in split.values()] == screen_spec["blocks"]
    assert len(np.unique(np.concatenate(list(split.values())))) == len(screen.block_names)
    hold["split"] = {k:[str(screen.block_names[j]) for j in v] for k,v in split.items()}

def remember_plan(hold, screen, modules, calibration, scores, rows, queue, lock):
    hold["modules"] = [{**m, **{k:np.asarray(m[k]).tolist() for k in ("counts","means","cov","diag")}} for m in modules]
    hold["scores"] = {m["panel"]:np.asarray(scores[m["panel"]]) for m in modules}
    hold["A_rows"] = np.asarray(rows)
    hold["A_block"] = np.asarray([str(x) for x in screen.block_names[screen.block_ids[rows]]])
    hold["queue"] = {a:np.asarray(c) for a,c in queue.items()}
    hold["calibration"] = calibration
    hold["cfg"] = lock["replay"]
    hold["verification"] = lock["verification"]
    hold["minimum_R_blocks"] = lock["split"]["minimum_R_blocks"]

def remember_reference(hold, screen, blocks, result):
    arms, retained, weights, n_zero = result
    tasks = [(m["panel"], t) for m in hold["modules"] for t in m["arms"][1:]]
    hold["tasks"] = tasks
    hold["R_blocks"] = np.asarray([str(x) for x in screen.block_names[blocks]])
    hold["R_contrasts"] = np.column_stack([arms[t]["SDI"][m]-arms[core.NTC]["SDI"][m] for m,t in tasks])
    hold["R_weights"] = np.asarray(weights)
    hold["R_zero_depth"] = n_zero
    hold["R_rows_by_arm"] = {a:len(rows) for a,rows in retained.items()}

def capture_original(args, source, lockfile, hold, screen_spec):
    joint0, verify0, split0, learn0 = phase.replay_joint_wt_ext, core.verify, core.split_blocks, core.learn_programs
    old_paths = {}
    def split_hook(screen, lock, rng):
        split = split0(screen, lock, rng)
        hold["block_count"] = len(screen.block_names)
        hold["split"] = {k:[str(screen.block_names[j]) for j in v] for k,v in split.items()}
        assert [len(x) for x in split.values()] == screen_spec["blocks"]
        return split
    def learn_hook(screen, fit, rows, counts, lock):
        programs, targets = learn0(screen, fit, rows, counts, lock)
        require_shape(screen, screen_spec)
        hold.update(programs=programs, nominated_targets=targets)
        return programs, targets
    def joint_hook(screen, modules, policies, cal, scores, rows, queue, lock):
        if not old_paths:
            remember_plan(hold, screen, modules, cal, scores, rows, queue, lock)
            assert cal["scale"] == screen_spec["scale"]
            print("Historical joint SDI state captured", flush=True)
            ans = joint0(screen, modules, policies, cal, scores, rows, queue, lock)
            old_paths["original"] = [s for s in ans[0] if s["policy"] in OLD_POLICIES]
            old_paths["scale_1"] = joint0(screen,modules,OLD_POLICIES,dict(cal,scale=1.0),scores,rows,queue,lock)[0]
            return ans
        return joint0(screen,modules,policies,cal,scores,rows,queue,lock)
    def verify_hook(screen, blocks, *extra):
        ans = verify0(screen,blocks,*extra)
        remember_reference(hold,screen,blocks,ans)
        return ans
    phase.replay_joint_wt_ext = joint_hook
    core.verify, core.split_blocks, core.learn_programs = verify_hook, split_hook, learn_hook
    historical = args.out/"historical"
    try:
        namespace=argparse.Namespace(h5ad=str(source),lock=lockfile,out_dir=historical,baseline_json=None,screen_name=args.screen)
        (phase.run if args.screen=="K562" else external.run)(namespace)
    finally:
        phase.replay_joint_wt_ext = joint0
        core.verify,core.split_blocks,core.learn_programs = verify0,split0,learn0
    expected = int(screen_spec["tasks"])
    verified = (np.isfinite(hold["R_contrasts"]).sum(axis=0)>=hold["minimum_R_blocks"])
    assert int(verified.sum())==expected
    archived = Path(core.__file__).parent/"source_data"
    parity = {}
    if args.screen == "K562":
        filenames=("step10_phase1_budget_curve.csv","step10_phase1_contrasts.csv","step10_low_depth_drift.csv")
    else:
        slug=args.screen.lower()
        filenames=tuple(f"step10_5_{slug}_{suffix}.csv" for suffix in ("budget_curve","contrasts","summary_B4_to_32","policy_B4_to_32"))
        frozen_path=archived/f"step10_5_{slug}_joint_derived_state.npz"
        with np.load(frozen_path,allow_pickle=False) as frozen:
            np.testing.assert_array_equal(hold["R_weights"],frozen["weights"])
            np.testing.assert_array_equal(hold["R_blocks"],frozen["R_blocks"].astype(str))
            np.testing.assert_allclose(hold["R_contrasts"][:,verified],frozen["SDI_R_matrix"][:,frozen["SDI_eligible"].astype(bool)],rtol=0,atol=1e-13)
        parity["reference_state"]=sha(frozen_path)
    for name in filenames:
        reconstructed=historical/name
        original=archived/name
        digest=sha(reconstructed)
        archived_hash=sha(original)
        max_diff=0.0
        if digest!=archived_hash:
            with reconstructed.open(encoding="utf-8",newline="") as a, original.open(encoding="utf-8",newline="") as b:
                ar,br=csv.DictReader(a),csv.DictReader(b)
                assert ar.fieldnames==br.fieldnames,name
                for x,y in zip(ar,br,strict=True):
                    for k,value in x.items():
                        if value==y[k]:
                            continue
                        diff=abs(float(value)-float(y[k]))
                        assert diff<=SPEC["parity_tol"],(name,k,value,y[k],diff)
                        max_diff=max(max_diff,diff)
        parity[name]={"archive_sha256":archived_hash,"reconstructed_sha256":digest,
                      "byte_identical":digest==archived_hash,"max_abs_numeric_difference":max_diff}
    print(f"Historical archive parity {args.screen}: {sum(parity[n]['byte_identical'] for n in filenames)}/{len(filenames)} byte-identical, all within tolerance",flush=True)
    return parity,old_paths

def rng_for(args, stage):
    return np.random.default_rng(np.random.SeedSequence(
        [args.seed,SPEC["screens"][args.screen]["index"],SPEC["stages"][stage]]))

def capture_split(args, source, lockfile, hold, screen_spec):
    lock=json.loads(lockfile.read_bytes())
    cfg=lock["replay"]
    with h5py.File(source,"r",rdcc_nbytes=128*1024**2) as file:
        screen=core.Screen(file,lock)
        split=core.split_blocks(screen,lock,rng_for(args,"partition"))
        hold["split"] = {k:[str(screen.block_names[j]) for j in v] for k,v in split.items()}
        screen.read_targets(split["I_fit"])
        screen.split_ntc(rng_for(args,"pseudo"))
        fit,n_candidates=core.fit_sample(screen,split["I_fit"],lock,rng_for(args,"fit"))
        screen.count_sources(fit[core.NTC][:200])
        remember_input(hold,screen,split,screen_spec)
        print("Split frozen",args.screen,args.seed,flush=True)
        fit_rows=core.joined_rows(fit)
        raw_fit=screen.read(fit_rows)
        programs,targets=core.learn_programs(screen,fit,fit_rows,raw_fit,lock)
        hold.update(programs=programs,nominated_targets=targets,I_fit_candidates=n_candidates)
        fit_scores,fit_diag,fit_valid=core.score(screen,raw_fit,programs,lock,diagonal=True)
        del raw_fit
        panels=[p for p in programs if p!="Z"]
        all_targets=[core.NTC,core.PSEUDO,*targets]
        caps=dict.fromkeys(all_targets,cfg["pilot_treatment"]*len(panels))
        caps[core.NTC]=max(cfg["pilot_ntc_scarce"]*len(panels),cfg["pilot_ntc_high"])
        caps[core.PSEUDO]=cfg["pilot_ntc_high"]
        pilot=screen.sample(split["I_pilot"],all_targets,{n:2*c for n,c in caps.items()},rng_for(args,"pilot"),False)
        pilot_rows=core.joined_rows(pilot)
        pilot_scores,pilot_valid=core.score_rows(screen,pilot_rows,programs,lock)
        pilot=core.retained_groups(pilot,pilot_rows,pilot_valid)
        panel_pilot=core.panel_streams(pilot,panels,rng_for(args,"pilot_stream"))
        modules,tasks,_,attrition=core.prepare_scenario(
            screen,("SDI","Layer_B",panels,targets,cfg["pilot_ntc_scarce"]),panel_pilot,
            fit_scores,fit_diag,fit_rows,fit,fit_valid,pilot_scores,pilot_rows,lock)
        hold.update(pilot_attrition=attrition,I_pilot_tasks=len(tasks))
        cal=core.calibrate(modules,cfg,"Layer_B")
        capacity=max(cfg["budget_packets"])*cfg["packet_cells"]*len(panels)
        pool=screen.sample(split["A"],all_targets,dict.fromkeys(all_targets,capacity),rng_for(args,"A"),False)
        rows=core.joined_rows(pool)
        scores,valid=core.score_rows(screen,rows,programs,lock)
        queue=core.panel_streams(core.retained_groups(pool,rows,valid),["single"],rng_for(args,"A_queue"))["single"]
        remember_plan(hold,screen,modules,cal,scores["SDI"],rows,queue,lock)
        assert all(np.isin(screen.block_ids[role_rows],split[role]).all()
                   for role,role_rows in (("I_fit",fit_rows),("I_pilot",pilot_rows),("A",rows)))
        arms, retained, _, zero=core.verify(screen,split["R"],programs,sorted({t for _,t in tasks}),lock,rng_for(args,"R_cells"))
        assert all(np.isin(screen.block_ids[a],split["R"]).all() for a in retained.values())
        n=len(split["R"])
        draws=rng_for(args,"R_draws").integers(n,size=(SPEC["draws"],n))
        weights=np.stack([np.bincount(draw,minlength=n) for draw in draws])
        remember_reference(hold,screen,split["R"],(arms,retained,weights,zero))
    return {},{}

def save_state(location, hold, old_paths, parity):
    arrays={k:hold.pop(k) for k in ("A_rows","A_block","R_blocks","R_contrasts","R_weights")}
    for j,(arm,rows) in enumerate(hold["queue"].items()):
        arrays[f"queue_{j}"]=rows
    for j,(name,values) in enumerate(hold["scores"].items()):
        arrays[f"score_{j}"]=values
    hold["queue"],hold["scores"]=list(hold["queue"]),list(hold["scores"])
    hold["historical_paths"],hold["historical_parity"]=old_paths,parity
    np.savez_compressed(location/"state.npz",**arrays)
    hold["state_sha256"]=sha(location/"state.npz")
    to_json(location/"prepared.json",hold)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen",choices=list(SPEC["screens"]),required=True)
    parser.add_argument("--seed",type=int)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--input-sha",required=True)
    args=parser.parse_args()
    assert args.seed is None or args.seed in SPEC["split_seeds"]
    screen_spec=SPEC["screens"][args.screen]
    path=core.input_path(args.input)
    assert path.name==screen_spec["input"] and path.stat().st_size==screen_spec["bytes"]
    assert len(args.input_sha)==64 and all(c in "0123456789abcdef" for c in args.input_sha)
    lockname="step3b_protocol_lock.json" if args.screen=="K562" else "step10_5_algorithm_transport_lock.json"
    lockfile=Path(core.__file__).parent/"source_data"/lockname
    args.out.mkdir(parents=True,exist_ok=False)
    hold={"started_utc":mark_epoch(),"screen":args.screen,"seed":args.seed,"scope":SPEC["scope"],
          "input":{"name":path.name,"size":path.stat().st_size,"sha256":args.input_sha},
          "versions":{"python":sys.version.split()[0],"numpy":np.__version__,"scipy":scipy.__version__,"h5py":h5py.__version__},
          "hashes":{p.name:sha(p) for p in (PROTOCOL,lockfile,Path(__file__),Path(core.__file__),Path(phase.__file__),Path(external.__file__))}}
    to_json(args.out/"start.json",hold)
    started=time.monotonic()
    try:
        fn=capture_original if args.seed is None else capture_split
        parity,old_paths=fn(args,path,lockfile,hold,screen_spec)
        hold["elapsed_seconds"]=round(time.monotonic()-started,2)
        save_state(args.out,hold,old_paths,parity)
        print("Prepared",args.screen,args.seed,"seconds",hold["elapsed_seconds"],flush=True)
    except Exception:
        (args.out/"failure.txt").write_text(traceback.format_exc(),encoding="utf-8")
        to_json(args.out/"failure_context.json",{k:hold[k] for k in ("screen","seed","split","nominated_targets","I_fit_candidates","I_pilot_tasks","pilot_attrition") if k in hold})
        raise

if __name__=="__main__":
    main()
