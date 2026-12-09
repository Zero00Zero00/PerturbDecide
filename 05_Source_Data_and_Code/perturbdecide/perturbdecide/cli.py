"""Evaluate locked actions or bound a specified gain from a separate CSV interface."""
import argparse
import csv
import json
import math
from pathlib import Path

from .decision import smoothed_equivalence_prob


LOSSES = {
    "threshold": {"within": (0.0, 1.0), "outside": (1.0, -1.0), "defer": None},
    "equivalence": {"equivalent": (1.0, -1.0), "divergent": (0.0, 1.0), "defer": None},
}
ALIASES = {"retain": "within", "advance": "outside"}


def number(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def read_csv(path, required, optional=()):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        names = rows.fieldnames or []
        if len(set(names)) != len(names) or not set(required) <= set(names) <= set(required) | set(optional):
            raise ValueError(f"{path.name}: expected {', '.join(required)}"
                             + (f" and optional {', '.join(optional)}" if optional else ""))
        by_id = {}
        for row in rows:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path.name}:{rows.line_num}: wrong number of fields")
            key = row["task_id"].strip()
            if not key or key in by_id:
                raise ValueError(f"{path.name}:{rows.line_num}: task IDs must be nonempty and unique")
            by_id[key] = row
    if not by_id:
        raise ValueError(f"{path.name}: no tasks")
    return by_id


def locked_actions(path, model):
    rows = read_csv(path, ("task_id", "baseline_action", "candidate_action"), ("weight",))
    actions = {}
    for key, row in rows.items():
        pair = [row[col].strip().lower() for col in ("baseline_action", "candidate_action")]
        if model == "threshold":
            pair = [ALIASES.get(action, action) for action in pair]
        if any(action not in LOSSES[model] for action in pair):
            raise ValueError(f"{key}: action is invalid for the {model} loss")
        weight = number(row.get("weight", "1"), f"{key} weight")
        if weight < 0:
            raise ValueError(f"{key}: weight must be nonnegative")
        actions[key] = (*pair, weight)
    if max(weight for _, _, weight in actions.values()) == 0:
        raise ValueError("At least one task must have positive weight")
    return actions


def evaluate(actions, model, defer, *, target=None, reference=None, margin=0.25, smoothing=0.15):
    if not 0 <= defer <= 1:
        raise ValueError("Defer cost must be in [0, 1]")
    if (target is None) == (reference is None):
        raise ValueError("Supply exactly one of a target or reference probabilities")
    losses = dict(LOSSES[model], defer=(defer, 0.0))
    upper = 1.0
    if model == "equivalence" and target is not None:
        if not math.isfinite(margin) or not math.isfinite(smoothing):
            raise ValueError("Margin and smoothing must be finite")
        upper = float(smoothed_equivalence_prob(0, epsilon=margin, h=smoothing))
    if target is not None and (not math.isfinite(target) or target <= 0):
        raise ValueError("The confirmation target must be positive and finite")
    if reference is not None and actions.keys() != reference.keys():
        raise ValueError("Reference and action task IDs must match exactly")
    weight_scale = max(weight for _, _, weight in actions.values())
    weight_sum = math.fsum(weight / weight_scale for _, _, weight in actions.values())
    baseline, candidate, differences, disagreements = [], [], [], []
    n_disagreements = 0
    for key, (a, b, weight) in actions.items():
        w = (weight / weight_scale) / weight_sum
        ai, aslope = losses[a]
        bi, bslope = losses[b]
        if a != b:
            disagreements.append(w)
            n_disagreements += 1
        if reference is None:
            # The directional advantage is affine, so its supremum is at an endpoint.
            differences.append(w * max(ai - bi, (ai + aslope * upper) - (bi + bslope * upper)))
        else:
            q = reference[key]
            if not math.isfinite(q) or not 0 <= q <= 1:
                raise ValueError(f"{key}: reference probability must be in [0, 1]")
            baseline.append(w * (ai + aslope * q))
            candidate.append(w * (bi + bslope * q))
    result = {"loss_model": model, "defer_cost": defer, "n_tasks": len(actions),
              "n_disagreements": n_disagreements, "disagreement_weight": math.fsum(disagreements)}
    if reference is None:
        bound = math.fsum(differences)
        result.update(confirmation_target=target, unit_range_bound=result["disagreement_weight"],
                      directional_upper_bound=bound,
                      target_ruled_out=bound < target and not math.isclose(bound, target, rel_tol=1e-12))
    else:
        a, b = math.fsum(baseline), math.fsum(candidate)
        result.update(baseline_loss=a, candidate_loss=b, candidate_gain=a-b)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("bound", "bound gain from action labels alone"),
                            ("score", "score actions on an explicit held-out reference")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("actions", type=Path)
        sub.add_argument("--loss", choices=LOSSES, default="threshold")
        sub.add_argument("--defer-cost", type=float, default=0.25)
        if name == "bound":
            sub.add_argument("--target", required=True, type=float)
            sub.add_argument("--margin", type=float, default=0.25)
            sub.add_argument("--smoothing", type=float, default=0.15)
        else:
            sub.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        actions = locked_actions(args.actions, args.loss)
        if args.command == "bound":
            result = evaluate(actions, args.loss, args.defer_cost, target=args.target,
                              margin=args.margin, smoothing=args.smoothing)
        else:
            rows = read_csv(args.reference, ("task_id", "reference_probability"))
            reference = {key: number(row["reference_probability"], f"{key} probability")
                         for key, row in rows.items()}
            result = evaluate(actions, args.loss, args.defer_cost, reference=reference)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
