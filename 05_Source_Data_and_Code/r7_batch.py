
"""Run the ordered public-screen R7 stages and retain all receipts and failures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from r7_prepare import SPEC, sha, to_json

ROOT=Path(__file__).resolve().parent

def stage_run(commands, logfile):
    logfile.parent.mkdir(parents=True,exist_ok=True)
    with logfile.open("x",encoding="utf-8") as log:
        for command in commands:
            status=subprocess.run([sys.executable,"-u",*map(str,command)],stdout=log,stderr=subprocess.STDOUT)
            if status.returncode:
                return status.returncode
    return 0

def prepared_command(screen, input_file, destination, checksum, seed=None):
    opts=["--seed",str(seed)] if seed is not None else []
    return [ROOT/"r7_prepare.py","--screen",screen,"--input",input_file,
            "--input-sha",checksum,"--out",destination,*opts]

def scored_command(prepared, output, seed=None):
    opts=["--queue-seed",str(seed)] if seed is not None else []
    return [ROOT/"r7_score.py","--prepared",prepared,"--out",output,*opts]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--stage",choices=("external","queues","splits"),required=True)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    screens=list(SPEC["screens"])
    base={screen:ROOT/"prepared"/screen/("original_attempt2" if screen=="K562" else "original") for screen in screens}
    result=ROOT/"results"
    expected=screens[:1] if args.stage=="external" else screens
    for name in expected:
        status=json.loads((result/name/"original"/"status.json").read_text(encoding="utf-8"))
        assert status["status"]=="complete" and status["parity"]["historical_trajectories_and_actions_exact"]
    input_files={key:args.data/SPEC["screens"][key]["input"] for key in screens}
    started=time.monotonic()
    jobs=screens[1:] if args.stage=="external" else [
        (key,num) for key in screens for num in SPEC["queue_seeds" if args.stage=="queues" else "split_seeds"]]
    def attempt(job):
        start=time.monotonic()
        if args.stage=="external":
            name=job
            checksum=sha(input_files[name])
            cmds=[prepared_command(name,input_files[name],base[name],checksum),scored_command(base[name],result/name/"original")]
            label=name
        else:
            name,seed=job
            kind="queue" if args.stage=="queues" else "split"
            label=f"{name}_{kind}_{seed}"
            out=result/name/f"{kind}_{seed}"
            if kind=="queue":
                cmds=[scored_command(base[name],out,seed)]
            else:
                reference=json.loads((base[name]/"prepared.json").read_text(encoding="utf-8"))
                prep=ROOT/"prepared"/name/f"split_{seed}"
                cmds=[prepared_command(name,input_files[name],prep,reference["input"]["sha256"],seed),
                      scored_command(prep,out)]
        logfile=ROOT/"logs"/f"{label}.log"
        print("Starting",label,flush=True)
        code=stage_run(cmds,logfile)
        print("Ended",label,"exit",code,"seconds",round(time.monotonic()-start,2),flush=True)
        return {"job":label,"exit_code":code,"log":logfile.name,"elapsed_seconds":round(time.monotonic()-start,2)}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes=list(pool.map(attempt,jobs))
    to_json(ROOT/f"{args.stage}_batch.json",
            {"stage":args.stage,"finished_utc":datetime.now(timezone.utc).isoformat(),
             "seconds":round(time.monotonic()-started,2),"outcomes":outcomes})
    raise SystemExit(1 if any(x["exit_code"] for x in outcomes) else 0)

if __name__=="__main__":
    main()
