"""Run two known-truth Gaussian allocation experiments with common packet queues."""
import argparse
import hashlib
import json
from dataclasses import dataclass
from math import erfc, sqrt
from pathlib import Path

import numpy as np

EPS, H, DEFER = .25, .15, .25
PACKET, BUDGET = 5, 4
DEVELOPMENT_SEED, CONFIRMATION_SEED = 2026112801, 2026112802
N_CONFIRMED = 20000
TOL = 1e-12
NODES, WEIGHTS = np.polynomial.legendre.leggauss(32)
SQRT_2PI = sqrt(2 * np.pi)
ndtr = np.frompyfunc(lambda x: .5 * erfc(-x / sqrt(2.)), 1, 1)


@dataclass(frozen=True)
class Module:
    weights: tuple
    means: tuple
    sd: float
    n_control: int

    def linear_weights(self):
        w = np.array(self.weights)
        return np.append(w, -w.sum())

    def cell_means(self):
        return np.append(self.means, 0.)

    def depths(self):
        return np.array([5] * len(self.weights) + [self.n_control])


def mean_module(delta, sd, n_control):
    return Module((.2,) * 5, (delta,) * 5, sd, n_control)


DESIGNS = {
    "A1": (mean_module(.10, .35, 20),),
    "A2": (mean_module(.10, .35, 200),),
    "A3": (Module((.5, .5, -.5, -.5), (.05, .05, -.05, -.05), .35, 20),),
    "B1": (mean_module(.02, .42, 20), mean_module(.24, .38, 20)),
    "B2": (mean_module(.24, .42, 20), mean_module(.02, .38, 20)),
    "B3": (mean_module(.24, .38, 20),),
}


def equivalence(mu, variance):
    scale = np.sqrt(H * H + variance)
    return (np.asarray(ndtr((EPS - mu) / scale), dtype=float)
            - np.asarray(ndtr((-EPS - mu) / scale), dtype=float))


def decisions(prob):
    return np.where(prob > 1 - DEFER, 0, np.where(prob < DEFER, 1, 2))


def expected_value(mu, variance, reduction):
    """Expected increase in improvement over defer, integrated at the risk kinks."""
    posterior_var = np.maximum(0., variance - reduction)
    # q is even and decreases in |mu|. Find both positive-side decision cutoffs.
    target = np.array([1 - DEFER, DEFER])
    lo = np.zeros((len(mu), 2))
    hi = np.ones_like(lo)
    for _ in range(36):
        mid = (lo + hi) / 2
        inside = equivalence(mid, posterior_var[:, None]) > target
        lo = np.where(inside, mid, lo)
        hi = np.where(inside, hi, mid)
    at_zero = equivalence(np.zeros_like(mu), posterior_var)
    root = np.where(at_zero[:, None] > target, (lo + hi)/2, 0.)
    inner, outer = root.T
    sd = np.sqrt(reduction)
    cutoffs = (np.stack([-outer, -inner, inner, outer], axis=1) - mu[:, None]) / sd[:, None]
    # Normal mass beyond 10 standard deviations is below 1.6e-23.
    edges = np.column_stack([np.full(len(mu), -10.), np.clip(cutoffs, -10., 10.),
                             np.full(len(mu), 10.)])
    # Only the two divergent tails and the equivalent middle can beat deferral.
    left, right = edges[:, [0, 2, 4]], edges[:, [1, 3, 5]]
    half = (right - left) / 2
    z = (right + left)[:, :, None] / 2 + half[:, :, None] * NODES
    q = equivalence(mu[:, None, None] + sd[:, None, None] * z,
                    posterior_var[:, None, None])
    benefit = np.maximum(np.stack([DEFER - q[:, 0], q[:, 1] - (1 - DEFER),
                                   DEFER - q[:, 2]], axis=1), 0)
    future = np.sum(half * ((benefit * np.exp(-z*z/2) / SQRT_2PI) @ WEIGHTS), axis=1)
    q_now = equivalence(mu, variance)
    current = np.maximum.reduce([q_now - (1 - DEFER), DEFER - q_now, np.zeros_like(q_now)])
    return np.maximum(0., future - current)


def generate(modules, rng, n):
    depths = np.concatenate([m.depths() for m in modules])
    means = np.concatenate([m.cell_means() for m in modules])
    sd = np.concatenate([np.repeat(m.sd, len(m.depths())) for m in modules])
    # Each arm's pilot and packet queue are generated independently. A policy
    # receives only its selected packet, by indexing its own purchase counter.
    pilot = [rng.normal(mu, sigma, size=(n, depth))
             for depth, mu, sigma in zip(depths, means, sd, strict=True)]
    queues = rng.normal(means[None, :, None, None], sd[None, :, None, None],
                        size=(n, len(sd), BUDGET, PACKET))
    return depths, sd**2, pilot, queues


def run_policy(modules, data, policy, plugin):
    depths, known, pilot, queues = data
    n = len(queues)
    row = np.arange(n)
    counts = np.broadcast_to(depths, (n, len(depths))).copy()
    sums = np.column_stack([x.sum(axis=1) for x in pilot])
    squares = np.column_stack([(x*x).sum(axis=1) for x in pilot])
    buys = np.zeros_like(counts)
    offsets = np.r_[0, np.cumsum([len(m.depths()) for m in modules])]
    weights = [m.linear_weights() for m in modules]
    module_slices = [slice(a, b) for a, b in zip(offsets[:-1], offsets[1:], strict=True)]

    def inference():
        estimated = (squares - sums*sums/counts) / (counts - 1) if plugin else known
        means = sums/counts
        variance = estimated/counts
        return means, variance

    for _ in range(BUDGET):
        cell_mean, cell_var = inference()
        action_scores, variance_scores = [], []
        for w, cols, module in zip(weights, module_slices, modules, strict=True):
            local_var = cell_var[:, cols]
            local_mean = cell_mean[:, cols]
            full = local_var * (PACKET / (counts[:, cols] + PACKET)) * w**2
            if policy == "A4-diag":
                # The diagonal of the contrast covariance contains one NTC
                # variance contribution for each constituent target.
                full[:, -1] = (local_var[:, -1] * PACKET / (counts[:, cols][:, -1] + PACKET)
                               * np.sum(np.asarray(module.weights)**2))
            variance_scores.append(full)
            if policy == "A6":
                # For a scalar Gaussian module with common costs and frozen
                # policy-local variances, the largest variance reduction
                # Blackwell-dominates other packets in the same module.
                best = full.argmax(axis=1)
                gain = expected_value(local_mean @ w, local_var @ (w*w), full[row, best])
                action_scores.append(gain)
        all_scores = np.concatenate(variance_scores, axis=1)
        action = all_scores.argmax(axis=1)
        if policy == "A6" and len(modules) > 1:
            values = np.column_stack(action_scores)
            best_module = values.argmax(axis=1)
            # Resolve numerical/exact ties by variance gain, then arm order.
            eligible = values[row, best_module][:, None] - values <= TOL
            best_module = np.where(eligible, np.column_stack(
                [s.max(axis=1) for s in variance_scores]), -np.inf).argmax(axis=1)
            module_actions = np.column_stack([s.argmax(axis=1) for s in variance_scores])
            action = offsets[best_module] + module_actions[row, best_module]
        new = queues[row, action, buys[row, action]]
        buys[row, action] += 1
        counts[row, action] += PACKET
        sums[row, action] += new.sum(axis=1)
        squares[row, action] += (new*new).sum(axis=1)

    cell_mean, cell_var = inference()
    theta = np.column_stack([cell_mean[:, c] @ w for c, w in zip(module_slices, weights, strict=True)])
    var = np.column_stack([cell_var[:, c] @ (w*w) for c, w in zip(module_slices, weights, strict=True)])
    calls = decisions(equivalence(theta, var))
    truth = np.array([m.cell_means() @ w for m, w in zip(modules, weights, strict=True)])
    q = equivalence(truth, 0.)
    loss = np.choose(calls, [1-q, q, DEFER])
    allocation = np.column_stack([buys[:, c].sum(axis=1) for c in module_slices])
    assert np.all(allocation.sum(axis=1) == BUDGET)
    return {"loss": loss.mean(axis=1), "mse": ((theta-truth)**2).mean(axis=1),
            "buys": buys, "calls": calls, "module_buys": allocation,
            "ntc_buys": buys[:, offsets[1:] - 1].sum(axis=1)}


def stats(x):
    mean = float(x.mean())
    mcse = float(x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": mean, "mcse": mcse, "ci95": [mean-1.96*mcse, mean+1.96*mcse]}


def paired(new, base):
    delta = new - base
    wins = int((delta < -TOL).sum())
    losses = int((delta > TOL).sum())
    return {**stats(delta), "wins": wins, "ties": len(delta)-wins-losses, "losses": losses,
            "win_rate": wins/len(delta), "relative_reduction": float(-delta.mean()/base.mean())}


def run(seed, n):
    results = {}
    for (name, modules), child in zip(DESIGNS.items(), np.random.SeedSequence(seed).spawn(len(DESIGNS)), strict=True):
        data = generate(modules, np.random.default_rng(child), n)
        baseline, candidate = ("A4-diag", "A4-cov") if name[0] == "A" else ("A4-cov", "A6")
        results[name] = {}
        for setting in ("known", "plug_in"):
            traces = {p: run_policy(modules, data, p, setting == "plug_in") for p in (baseline, candidate)}
            assert all(np.isfinite(t["loss"]).all() and np.isfinite(t["mse"]).all() for t in traces.values())
            if name == "B3":
                assert np.array_equal(traces[baseline]["buys"], traces[candidate]["buys"])
                assert np.array_equal(traces[baseline]["calls"], traces[candidate]["calls"])
            if name == "A3":
                assert np.all(traces[candidate]["ntc_buys"] == 0)
            results[name][setting] = {
                "baseline": baseline, "candidate": candidate,
                "policies": {p: {
                    "loss": stats(t["loss"]), "mse": stats(t["mse"]),
                    "ntc_packets": float(t["ntc_buys"].mean()),
                    "module_budget_fraction": (t["module_buys"].mean(axis=0)/BUDGET).tolist(),
                    "arm_packets": t["buys"].mean(axis=0).tolist(),
                    "decision_fractions_eq_div_defer": np.stack(
                        [(t["calls"] == j).mean(axis=0) for j in range(3)], axis=-1).tolist(),
                } for p, t in traces.items()},
                "paired_loss_candidate_minus_baseline": paired(traces[candidate]["loss"], traces[baseline]["loss"]),
                "paired_mse_candidate_minus_baseline": paired(traces[candidate]["mse"], traces[baseline]["mse"]),
                "n": n,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["development", "confirmation"], default="confirmation")
    args = parser.parse_args()
    if args.phase == "development":
        data = run(DEVELOPMENT_SEED, 64)
        a1 = data["A1"]["known"]["policies"]
        a2 = data["A2"]["known"]["policies"]
        assert a1["A4-cov"]["ntc_packets"] == 3 and a1["A4-diag"]["ntc_packets"] == 0.
        assert a2["A4-cov"]["ntc_packets"] == a2["A4-diag"]["ntc_packets"] == 0.
        print("Development invariants passed; no development data exported.")
        return
    results = run(CONFIRMATION_SEED, N_CONFIRMED)
    source = Path(__file__).resolve()
    record = {
        "scope": "synthetic Gaussian data only",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seeds": {"development": DEVELOPMENT_SEED, "confirmation": CONFIRMATION_SEED},
        "replications_per_scenario_setting": N_CONFIRMED,
        "packet_size": PACKET, "budget": BUDGET,
        "decision": {"epsilon": EPS, "h": H, "c_U": DEFER, "tie_tolerance": TOL},
        "scenario_modules": {name: [vars(m) for m in modules] for name, modules in DESIGNS.items()},
        "inference": ("Independent normal group means with a flat mean prior. Known per-cell "
                      "variance, or per-arm unbiased sample variance from owned pilot and packets "
                      "plugged in identically for planning and terminal inference."),
        "lookahead": ("One-step normal predictive decision value; sum across equally weighted independent "
                      "modules. Plugin holds current variance estimates fixed in the hypothetical update "
                      "and re-estimates after actual acquisitions. Same complete menu of all treatments "
                      "and NTCs in each module at unit cost."),
        "loss_scoring": "Smoothed terminal loss at fixed true delta, averaged equally over modules.",
        "ci": "Paired or single-policy standard error times 1.96, without multiplicity adjustment.",
        "results": results,
    }
    out = source.with_name("two_layer_identification_results.json")
    out.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Wrote {out.name} with {N_CONFIRMED:,} replicates per scenario and setting.")


if __name__ == "__main__":
    main()
