"""Shared-control covariance decomposition, linear estimands, and crossover size m*."""
import math
from typing import Dict, Optional
import numpy as np


def decompose_shared_control_variance(
    v_treatment: np.ndarray,
    v_shared_ntc: float,
    tau2_donor: Optional[np.ndarray] = None,
    n_donors: int = 1,
    estimand: str = "F",
) -> Dict[str, float]:
    """Decompose per-target variance into treatment, shared NTC, and donor terms.

    Parameters
    ----------
    v_treatment : np.ndarray
        Per-target treatment measurement variance V_{e,p} (for panel mean).
    v_shared_ntc : float
        Shared NTC variance V_c common to all targets (never diluted by target count M).
    tau2_donor : np.ndarray, optional
        Per-target biological donor heterogeneity tau_p^2. Included only when estimand == 'P'.
    n_donors : int
        Number of donors n.
    estimand : {'F', 'P'}
        'F' for fixed-panel estimand (excludes tau^2/n); 'P' for population estimand.
    """
    ve = np.asarray(v_treatment, dtype=float)
    if np.any(ve < 0) or v_shared_ntc < 0:
        raise ValueError("Variance components must be non-negative")
    if estimand not in {"F", "P"}:
        raise ValueError("estimand must be 'F' (fixed panel) or 'P' (population)")

    donor_term = np.zeros_like(ve)
    if estimand == "P" and tau2_donor is not None:
        donor_term = np.asarray(tau2_donor, dtype=float) / float(n_donors)

    total = ve + v_shared_ntc + donor_term
    mean_total = float(np.mean(total))
    eps = 1e-18
    return {
        "estimand": estimand,
        "n_targets": int(ve.size),
        "mean_total_variance": mean_total,
        "mean_treatment_variance": float(np.mean(ve)),
        "shared_ntc_variance": float(v_shared_ntc),
        "mean_donor_variance": float(np.mean(donor_term)),
        "eta_ntc": float(v_shared_ntc / max(mean_total, eps)),
        "eta_treatment": float(np.mean(ve) / max(mean_total, eps)),
        "eta_donor": float(np.mean(donor_term) / max(mean_total, eps)),
    }


def linear_estimand_variance(
    weights: np.ndarray,
    v_treatment: np.ndarray,
    v_shared_ntc: float,
    tau2_donor: Optional[np.ndarray] = None,
    n_donors: int = 1,
    estimand: str = "F",
) -> Dict[str, float]:
    """Compute variance of w^T Delta_hat under Sigma = diag(V_e + tau^2/n) + V_c 11^T.

    For zero-sum contrasts (sum(w) == 0), the shared NTC term V_c * (sum(w))^2 cancels exactly.
    """
    w = np.asarray(weights, dtype=float)
    ve = np.asarray(v_treatment, dtype=float)
    if w.shape != ve.shape:
        raise ValueError("weights and v_treatment must share identical shape")
    donor_term = np.zeros_like(ve)
    if estimand == "P" and tau2_donor is not None:
        donor_term = np.asarray(tau2_donor, dtype=float) / float(n_donors)

    diag_var = float(np.sum((w ** 2) * (ve + donor_term)))
    w_sum = float(np.sum(w))
    shared_var = float(v_shared_ntc * (w_sum ** 2))
    return {
        "total_variance": diag_var + shared_var,
        "target_specific_variance": diag_var,
        "shared_ntc_variance": shared_var,
        "weight_sum": w_sum,
    }


def expected_crossover_panel_size(
    delta_v_treatment: float,
    delta_v_shared_ntc: float,
    max_m: int = 30,
) -> Optional[int]:
    """Smallest integer panel size m <= max_m where NTC gain strictly beats treatment gain / m^2.

    For an equally weighted same-direction mean over m targets, adding one treatment packet
    reduces joint variance by delta_v_treatment / m^2, whereas adding one NTC packet reduces
    joint variance by delta_v_shared_ntc.
    """
    if delta_v_shared_ntc <= 0:
        return None
    if delta_v_treatment <= 0:
        return 1
    m_star = int(math.floor(math.sqrt(delta_v_treatment / delta_v_shared_ntc))) + 1
    return m_star if m_star <= max_m else None
