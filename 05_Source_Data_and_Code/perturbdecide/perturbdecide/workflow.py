"""End-to-end pilot auditing workflow implementing v1.8 §6.2 output contract."""
from typing import Dict, Optional, Sequence
import numpy as np

from .covariance import decompose_shared_control_variance, expected_crossover_panel_size
from .decision import classify_action_phase, compute_blind_directional_cap


def audit_pilot(
    v_treatment: np.ndarray,
    v_shared_ntc: float,
    delta_v_treatment: float,
    delta_v_shared_ntc: float,
    estimand_use: str = "equivalence",
    estimand_level: str = "F",
    tau2_donor: Optional[np.ndarray] = None,
    n_donors: int = 1,
    actions_baseline: Optional[Sequence[str]] = None,
    actions_candidate: Optional[Sequence[str]] = None,
    power_anchor: float = 0.01045828,
) -> Dict[str, object]:
    """Run the four-part PerturbDecide pilot audit contract."""
    var_diag = decompose_shared_control_variance(
        v_treatment=v_treatment,
        v_shared_ntc=v_shared_ntc,
        tau2_donor=tau2_donor,
        n_donors=n_donors,
        estimand=estimand_level,
    )
    m_star = expected_crossover_panel_size(delta_v_treatment, delta_v_shared_ntc)
    cap_diag = None
    blind_cap = 1.0
    if actions_baseline is not None and actions_candidate is not None:
        cap_diag = compute_blind_directional_cap(actions_baseline, actions_candidate)
        blind_cap = cap_diag["directional_cap"]

    phase_diag = classify_action_phase(
        eta_ntc=var_diag["eta_ntc"],
        eta_donor=var_diag["eta_donor"],
        estimand_use=estimand_use,
        blind_cap=blind_cap,
        power_anchor=power_anchor,
    )
    return {
        "variance_decomposition": var_diag,
        "crossover_panel_size_m_star": m_star,
        "blind_directional_cap": cap_diag,
        "action_phase": phase_diag,
    }
