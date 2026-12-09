"""Common-queue A5 comparison and one-at-a-time loss sensitivity for Step 2."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

import run_two_layer_identification as step2


def a5(modules, data, plugin):
    depths, known, pilot, queues = data
    n = len(queues)
    row = np.arange(n)
    counts = np.tile(depths, (n, 1))
    sums = np.column_stack([x.sum(axis=1) for x in pilot])
    squares = np.column_stack([(x*x).sum(axis=1) for x in pilot])
    buys = np.zeros_like(counts)
    offsets = np.r_[0, np.cumsum([len(m.depths()) for m in modules])]
    groups = [slice(a, b) for a, b in zip(offsets[:-1], offsets[1:])]
    weights = [m.linear_weights() for m in modules]
    critical = norm.isf(.025)

    def power(variance):
        z = step2.EPS / np.sqrt(np.maximum(variance, np.finfo(float).tiny))
        return ndtr(z - critical) + ndtr(-z - critical)

    def variance():
        per_cell = (squares - sums*sums/counts) / (counts - 1) if plugin else known
        return per_cell / counts

    for _ in range(step2.BUDGET):
        scores = []
        for w, group in zip(weights, groups):
            components = variance()[:, group] * w**2
            total = components.sum(axis=1, keepdims=True)
            drop = components * step2.PACKET / (counts[:, group] + step2.PACKET)
            scores.append(power(total - drop) - power(total))
        action = np.concatenate(scores, axis=1).argmax(axis=1)
        new = queues[row, action, buys[row, action]]
        buys[row, action] += 1
        counts[row, action] += step2.PACKET
        sums[row, action] += new.sum(axis=1)
        squares[row, action] += (new*new).sum(axis=1)
    theta = np.column_stack([(sums[:, g] / counts[:, g]) @ w for w,g in zip(weights,groups)])
    var = np.column_stack([variance()[:, g] @ (w*w) for w,g in zip(weights,groups)])
    truth = np.array([m.cell_means() @ w for m,w in zip(modules,weights)])
    q = step2.equivalence(truth, 0.)
    loss = np.choose(step2.decisions(step2.equivalence(theta,var)), [1-q,q,step2.DEFER])
    return {"loss":loss.mean(axis=1), "mse":((theta-truth)**2).mean(axis=1),
            "ntc_buys":buys[:,offsets[1:]-1].sum(axis=1),
            "module_buys":np.column_stack([buys[:,g].sum(axis=1) for g in groups])}


def main():
    root = Path(__file__).resolve().parent
    original = root / "two_layer_identification_results.json"
    reference = json.loads(original.read_bytes())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(Path(step2.__file__)) == reference["source_sha256"]
    n, seed = step2.N_CONFIRMED, step2.CONFIRMATION_SEED
    # Reuse the original data, quadrature and policy logic. Vectorized CDF
    # and central-setting parity verify the implementation across runtimes.
    step2.ndtr = ndtr
    settings = {"central":(.25,.15,.25), "epsilon_0.20":(.20,.15,.25), "epsilon_0.30":(.30,.15,.25),
                "h_0.10":(.25,.10,.25), "h_0.20":(.25,.20,.25),
                "defer_0.15":(.25,.15,.15), "defer_0.35":(.25,.15,.35)}
    results = {}
    max_parity = 0.
    children = np.random.SeedSequence(seed).spawn(len(step2.DESIGNS))
    for design, child in zip(step2.DESIGNS, children):
        modules = step2.DESIGNS[design]
        data = step2.generate(modules, np.random.default_rng(child), n)
        results[design] = {}
        for setting, params in settings.items():
            if design.startswith("A") and setting != "central":
                continue
            step2.EPS, step2.H, step2.DEFER = params
            modes = {}
            for mode in ("known", "plug_in"):
                plugin = mode == "plug_in"
                original_policies = ("A4-diag","A4-cov") if design.startswith("A") else ("A4-cov","A6")
                traces = {p:step2.run_policy(modules,data,p,plugin) for p in original_policies}
                traces["A5"] = a5(modules,data,plugin)
                summaries = {}
                for p,t in traces.items():
                    summaries[p] = {"loss":step2.stats(t["loss"]), "mse":step2.stats(t["mse"]),
                                    "mean_ntc_packets":float(t["ntc_buys"].mean()),
                                    "module_budget_fraction":(t["module_buys"].mean(axis=0)/step2.BUDGET).tolist()}
                    if setting=="central" and p!="A5":
                        expected = reference["results"][design][mode]["policies"][p]
                        max_parity = max(max_parity, *(abs(summaries[p][k]["mean"]-expected[k]["mean"]) for k in ("loss","mse")))
                pairs = [(original_policies[1],"A4-cov" if design.startswith("B") else "A4-diag"), ("A5","A4-cov")]
                if design.startswith("B"):
                    pairs.append(("A6","A5"))
                modes[mode] = {"policies":summaries, "paired_loss":{
                    f"{a}_minus_{b}":step2.paired(traces[a]["loss"],traces[b]["loss"]) for a,b in pairs}}
            results[design][setting] = modes
            print(design,setting,flush=True)
    assert max_parity <= 1e-10, max_parity
    out = {"scope":"Step 2 Gaussian common queues only", "n":n, "seed":seed,
           "step2_result_sha256":sha(original), "source_sha256":sha(Path(__file__)),
           "central_baseline_parity_max_abs":max_parity,
           "settings_epsilon_h_defer":settings,
           "a5_objective":"max one-step gain in two-sided normal-theory power at abs(theta)=epsilon for H0 theta=0, alpha=.05, unit-cost packets",
           "results":results}
    (root/"step5_alignment_results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
