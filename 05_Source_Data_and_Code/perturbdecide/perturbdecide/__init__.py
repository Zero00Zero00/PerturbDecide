"""PerturbDecide: Decision-oriented shared-control auditing and follow-up design."""

from .scoring import check_readout_eligibility, compute_depth_invariant_score
from .covariance import (
    decompose_shared_control_variance,
    linear_estimand_variance,
    expected_crossover_panel_size,
)
from .decision import (
    smoothed_equivalence_prob,
    smoothed_equivalence_risk,
    compute_blind_directional_cap,
    classify_action_phase,
)
from .workflow import audit_pilot

__all__ = [
    "check_readout_eligibility",
    "compute_depth_invariant_score",
    "decompose_shared_control_variance",
    "linear_estimand_variance",
    "expected_crossover_panel_size",
    "smoothed_equivalence_prob",
    "smoothed_equivalence_risk",
    "compute_blind_directional_cap",
    "classify_action_phase",
    "audit_pilot",
]
__version__ = "0.1.0"
