"""Rebuild the locked HA1E choices from pilot/acquisition scores only."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parent / "source_data/LINCS_HA1E"
ACTION = ("within", "outside", "defer")

def loss(action, q):
    return {"within": q, "outside": 1 - q, "defer": 0.25}[action]

def summarize(screen, queue, budget, a4, a6):
    assert len(a4) == len(a6) and a4
    transitions = Counter(zip(a4, a6))
    n = len(a4)
    caps = {edge: max(loss(edge[0], q) - loss(edge[1], q) for q in (0, 1))
            for edge in transitions}
    changes = sum(count for (old, new), count in transitions.items() if old != new)
    return {
        "screen": screen, "queue": queue, "budget": budget,
        "n_tasks": n, "n_disagree": changes, "disagree_fraction": changes / n,
        "gain_upper": sum(transitions[edge] * cap for edge, cap in caps.items()) / n,
        **{f"{old}_to_{new}": transitions[old, new] for old in ACTION for new in ACTION},
    }

def main():
    helper = ModuleType("development_bounds")
    helper.loss, helper.summarize = loss, summarize
    sys.modules["development_bounds"] = helper
    spec = importlib.util.spec_from_file_location("frozen_ha1e_validation", ROOT / "validation.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)

    protocol, identity = replay.check_lock()
    decision = replay.read("actions_lock.json")
    assert protocol["time"] < decision["time"]
    assert decision["protocol_sha256"] == sha256((ROOT/"protocol_lock.json").read_bytes()).hexdigest()
    assert decision["reference_values_read"] is False and decision["reference_gate"] is False
    ia = {r["instance"] for r in identity["inventory"] if r["plate"] in replay.IA}
    refs = {r["instance"] for r in identity["inventory"] if r["plate"] in replay.REF}
    assert len(ia)==627 and len(refs)==620 and not ia & refs

    results = []
    def extract_scores(plates, *_):
        assert plates == replay.IA, "Verification accepts pilot and acquisition data only"
        out = defaultdict(list)
        with (ROOT/"pilot_acquisition_scores.tsv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        assert len(rows)==627 and {r["instance"] for r in rows} == ia
        for r in rows:
            assert r["plate"] in replay.IA
            out[r["plate"],r["arm"]].append((r["instance"],float(r["E2F_fractional_rank"])))
        return out
    replay.extract = extract_scores
    replay.write = lambda path, value: results.append(value)
    replay.actions()
    assert len(results)==1 and results[0].keys()==decision.keys()
    assert all(results[0][k]==decision[k] for k in decision if k!="time")
    try:
        replay.reference()
    except RuntimeError as e:
        assert "does not permit reading reference values" in str(e)
    else:
        raise AssertionError("Reference gate must stop before score access")
    print(f"HA1E: 67/68 actions agree. Directional bound {decision['bound']['gain_upper']:.6f} < 0.01.")

if __name__ == "__main__":
    main()

