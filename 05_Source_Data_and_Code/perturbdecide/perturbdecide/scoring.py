"""Depth-invariant program scoring (S_DI) and readout eligibility auditing."""
from typing import Dict
import numpy as np


def check_readout_eligibility(
    ref_cpm: np.ndarray,
    total_signature_genes: int,
    cpm_threshold: float = 1.0,
    min_detected_fraction: float = 0.80,
) -> Dict[str, float]:
    """Audit whether a gene program passes the baseline detectability gate.

    Parameters
    ----------
    ref_cpm : np.ndarray
        Reference TMM-CPM values for mapped signature genes in development NTCs.
    total_signature_genes : int
        Original unmapped signature size (denominator is never shrunk).
    cpm_threshold : float
        Minimum CPM threshold for a gene to be counted as detectable (default 1.0).
    min_detected_fraction : float
        Required detected fraction over original signature size (default 0.80).
    """
    ref_cpm = np.asarray(ref_cpm, dtype=float)
    if total_signature_genes <= 0:
        raise ValueError("total_signature_genes must be positive")
    detected = int(np.sum(ref_cpm >= cpm_threshold))
    fraction = detected / float(total_signature_genes)
    return {
        "detected_genes": detected,
        "total_signature_genes": int(total_signature_genes),
        "detected_fraction": fraction,
        "passed_gate": bool(fraction >= min_detected_fraction),
    }


def compute_depth_invariant_score(
    tmm_cpm: np.ndarray,
    ref_cpm: np.ndarray,
    pseudocount: float = 1.0,
) -> np.ndarray:
    """Compute depth-invariant program score S_DI by aggregating prior to log2.

    A = mean_m((TMM_CPM_m + pseudocount) / (ref_cpm_m + pseudocount))
    S_DI = log2(A)

    At exact reference abundance (tmm_cpm == ref_cpm), S_DI is identically 0.0.
    """
    tmm_cpm = np.asarray(tmm_cpm, dtype=float)
    ref_cpm = np.asarray(ref_cpm, dtype=float)
    if tmm_cpm.shape[-1] != ref_cpm.shape[-1]:
        raise ValueError("Last dimension of tmm_cpm must match ref_cpm length")
    if np.any(tmm_cpm < 0) or np.any(ref_cpm < 0):
        raise ValueError("CPM values must be non-negative")
    ratios = (tmm_cpm + pseudocount) / (ref_cpm + pseudocount)
    agg = np.mean(ratios, axis=-1)
    return np.log2(agg)
