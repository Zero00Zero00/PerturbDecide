"""Smoothed equivalence risk, blind directional cap, and action phase classification."""
import math
from typing import Dict, Sequence
import numpy as np

_ERF_VEC = np.vectorize(math.erf, otypes=[float])


def _norm_cdf(z):
    """Standard normal CDF via Python stdlib math.erf (zero SciPy dependency)."""
    arr = np.asarray(z, dtype=float)
    res = 0.5 * (1.0 + _ERF_VEC(arr / math.sqrt(2.0)))
    return float(res) if arr.ndim == 0 else res


def smoothed_equivalence_prob(
    x: np.ndarray,
    epsilon: float = 0.25,
    h: float = 0.15,
) -> np.ndarray:
    """Compute smoothed equivalence probability q_h(x) = P(|x + Z| < epsilon), Z ~ N(0, h^2)."""
    x = np.asarray(x, dtype=float)
    if h <= 0 or epsilon <= 0:
        raise ValueError("epsilon and h must be strictly positive")
    return _norm_cdf((epsilon - x) / h) - _norm_cdf((-epsilon - x) / h)


def smoothed_equivalence_risk(
    posterior_mean: np.ndarray,
    posterior_sd: np.ndarray,
    epsilon: float = 0.25,
    h: float = 0.15,
    c_defer: float = 0.25,
) -> Dict[str, np.ndarray]:
    """Compute posterior smoothed equivalence probability, Bayes action, and risk.

    Because X | D ~ N(mu, sd^2) and Z ~ N(0, h^2) independently,
    E[q_h(X) | D] = P(|X + Z| < epsilon | D) with total scale sqrt(h^2 + sd^2).
    """
    mu = np.asarray(posterior_mean, dtype=float)
    sd = np.asarray(posterior_sd, dtype=float)
    scale = np.sqrt(h ** 2 + sd ** 2)
    pi = _norm_cdf((epsilon - mu) / scale) - _norm_cdf((-epsilon - mu) / scale)

    loss_eq = 1.0 - pi
    loss_div = pi
    loss_def = np.full_like(pi, float(c_defer))

    # Tie-break rule from v1.8 §5.1: prefer defer, then equivalent, then divergent.
    risk = np.minimum(loss_def, np.minimum(loss_eq, loss_div))
    actions = np.where(
        loss_def <= np.minimum(loss_eq, loss_div),
        "defer",
        np.where(loss_eq <= loss_div, "equivalent", "divergent"),
    )
    return {
        "pi": pi,
        "actions": actions,
        "target_risk": risk,
        "mean_risk": float(np.mean(risk)),
    }


def compute_blind_directional_cap(
    actions_baseline: Sequence[str],
    actions_candidate: Sequence[str],
    epsilon: float = 0.25,
    h: float = 0.15,
    c_defer: float = 0.25,
) -> Dict[str, float]:
    """Compute the analytical blind directional upper bound on A4 - A6 smoothed gain.

    Uses locked actions over the full denominator M without inspecting held-out E outcomes.
    Since 0 <= q_h(x) <= q_max = 2*Phi(epsilon/h) - 1:
      - defer -> equivalent: max gain = c_defer - (1 - q_max)
      - defer -> divergent:  max gain = c_defer - 0 = c_defer
      - equivalent -> defer: max gain = 1 - c_defer
      - divergent -> defer:  max gain = q_max - c_defer
      - equivalent <-> divergent: max gain = max(2*q_max - 1, 1) (bounded by 1)
    """
    if len(actions_baseline) != len(actions_candidate) or len(actions_baseline) == 0:
        raise ValueError("Action lists must be non-empty and have equal length")

    q_max = float(2.0 * _norm_cdf(epsilon / h) - 1.0)
    m_total = len(actions_baseline)
    disagreements = 0
    total_cap = 0.0

    for a4, a6 in zip(actions_baseline, actions_candidate):
        if a4 == a6:
            continue
        disagreements += 1
        if a4 == "defer" and a6 == "equivalent":
            gain_max = max(0.0, c_defer - (1.0 - q_max))
        elif a4 == "defer" and a6 == "divergent":
            gain_max = c_defer
        elif a4 == "equivalent" and a6 == "defer":
            gain_max = 1.0 - c_defer
        elif a4 == "divergent" and a6 == "defer":
            gain_max = max(0.0, q_max - c_defer)
        elif a4 == "equivalent" and a6 == "divergent":
            gain_max = 1.0
        elif a4 == "divergent" and a6 == "equivalent":
            gain_max = max(0.0, 2.0 * q_max - 1.0)
        else:
            raise ValueError(f"Unsupported action pair: ({a4}, {a6})")
        total_cap += gain_max

    return {
        "n_targets": m_total,
        "n_disagreements": disagreements,
        "q_max": q_max,
        "directional_cap": total_cap / float(m_total),
    }


def classify_action_phase(
    eta_ntc: float,
    eta_donor: float,
    estimand_use: str = "equivalence",
    normalized_donor_cost_ratio: float = 1.0,
    blind_cap: float = 1.0,
    power_anchor: float = 0.01045828,
) -> Dict[str, str]:
    """Locate a pilot screen on the four-phase PerturbDecide action diagram."""
    if blind_cap < 0.25 * power_anchor:
        return {
            "phase": "Phase IV (Blind stop / defer)",
            "recommendation": "Do not unblind or spend follow-up budget; directional cap is far below power anchor.",
        }
    if estimand_use in {"ranking", "zero_sum_contrast"}:
        if eta_donor > 0.50 and normalized_donor_cost_ratio <= 2.0:
            return {
                "phase": "Phase III (Donor-heterogeneity dominated)",
                "recommendation": "Add independent biological donors rather than deeper sequencing.",
            }
        return {
            "phase": "Phase II (Targeted treatment dominated)",
            "recommendation": "Shared NTC cancels; allocate cells to boundary treatment targets.",
        }
    if eta_donor > 0.50 and normalized_donor_cost_ratio <= 2.0:
        return {
            "phase": "Phase III (Donor-heterogeneity dominated)",
            "recommendation": "Add independent biological donors; cell depth has diminishing returns.",
        }
    if eta_ntc >= 0.20:
        return {
            "phase": "Phase I (Shared-control dominated)",
            "recommendation": "Prioritize NTC supplementation for same-direction joint estimands.",
        }
    return {
        "phase": "Phase II (Targeted treatment dominated)",
        "recommendation": "NTC pool is saturated; allocate cells to boundary targets or check blind cap.",
    }
