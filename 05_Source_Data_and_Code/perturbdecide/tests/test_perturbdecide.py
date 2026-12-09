"""Unit tests verifying structural counterexamples, analytical bounds, and frozen CF E-pool parity."""
import json
import unittest
from pathlib import Path
import numpy as np

from perturbdecide import (
    check_readout_eligibility,
    compute_depth_invariant_score,
    decompose_shared_control_variance,
    linear_estimand_variance,
    expected_crossover_panel_size,
    smoothed_equivalence_prob,
    compute_blind_directional_cap,
    audit_pilot,
)


class TestPerturbDecide(unittest.TestCase):
    def test_readout_eligibility_m5890_floor(self):
        ref_rest = np.array([2.0] * 156 + [0.2] * 44)
        res = check_readout_eligibility(ref_rest, total_signature_genes=200)
        self.assertFalse(res["passed_gate"])
        self.assertAlmostEqual(res["detected_fraction"], 0.78)

        ref_stim = np.array([2.0] * 165 + [0.2] * 35)
        res_stim = check_readout_eligibility(ref_stim, total_signature_genes=200)
        self.assertTrue(res_stim["passed_gate"])

    def test_depth_invariant_score_exact_zero_at_reference(self):
        ref = np.array([1.0, 10.0, 50.0, 200.0])
        score = compute_depth_invariant_score(ref, ref)
        self.assertAlmostEqual(float(score), 0.0, places=12)

        doubled = 2.0 * ref + 1.0  # (tmm + 1)/(ref + 1) == 2
        self.assertAlmostEqual(float(compute_depth_invariant_score(doubled, ref)), 1.0, places=12)

    def test_counterexample_1_shared_ntc_ceiling_invariant_to_M(self):
        """V_c must never decay as 1/M when target count M grows from 100 to 800."""
        vc = 0.02
        r100 = decompose_shared_control_variance(np.full(100, 1e-6), v_shared_ntc=vc)
        r800 = decompose_shared_control_variance(np.full(800, 1e-6), v_shared_ntc=vc)
        self.assertAlmostEqual(r100["shared_ntc_variance"], vc, places=12)
        self.assertAlmostEqual(r800["shared_ntc_variance"], vc, places=12)
        self.assertGreater(r800["eta_ntc"], 0.999)

    def test_counterexample_2_zero_sum_contrast_and_rank_shift_invariance(self):
        """Shared NTC term cancels identically for zero-sum weights and does not alter ranking."""
        w = np.array([1.0, -1.0, 0.5, -0.5])
        res = linear_estimand_variance(w, np.full(4, 0.04), v_shared_ntc=0.5)
        self.assertAlmostEqual(res["shared_ntc_variance"], 0.0, places=15)

        effects = np.array([0.4, 0.1, 0.8, -0.2, 0.5])
        shifted = effects - 0.37  # common NTC shift
        np.testing.assert_array_equal(np.argsort(-effects), np.argsort(-shifted))

    def test_two_target_analytical_counterexample_h015(self):
        """v1.8 §5.3 two-target counterexample: x=(0.249, 0.400), eps=0.25, h=0.15 -> +0.3391319512."""
        q = smoothed_equivalence_prob(np.array([0.249, 0.400]), epsilon=0.25, h=0.15)
        # A4 declares equivalent for both -> loss = 1 - q; A6 declares divergent -> loss = q
        # Gain (A4 - A6) = mean(1 - 2*q)
        gain = float(np.mean(1.0 - 2.0 * q))
        self.assertAlmostEqual(gain, 0.3391319512, delta=1e-4)

    def test_cd4_blind_directional_cap_parity(self):
        """Verify exact two-axis CD4 cap 0.00057907 from 3/800 defer->equivalent shifts."""
        a4_ax1 = ["equivalent"] * 399 + ["defer"]
        a6_ax1 = ["equivalent"] * 400
        a4_ax2 = ["equivalent"] * 398 + ["defer", "defer"]
        a6_ax2 = ["equivalent"] * 400
        c1 = compute_blind_directional_cap(a4_ax1, a6_ax1, epsilon=0.25, h=0.15, c_defer=0.25)
        c2 = compute_blind_directional_cap(a4_ax2, a6_ax2, epsilon=0.25, h=0.15, c_defer=0.25)
        two_axis_cap = 0.5 * (c1["directional_cap"] + c2["directional_cap"])
        self.assertAlmostEqual(two_axis_cap, 0.00057907, delta=1e-7)

    def test_cf_e_pool_m_star_parity_with_frozen_json(self):
        """Cross-check m* calculation against all 7 groups in cf_E_confirmation_results.json."""
        cf_json = Path(__file__).resolve().parents[2] / "source_data" / "cf_E_confirmation_results.json"
        if not cf_json.exists():
            self.skipTest("Frozen CF E JSON not present")
        data = json.loads(cf_json.read_text(encoding="utf-8"))
        for row in data["results"]:
            e = row["E"]
            m_calc = expected_crossover_panel_size(
                e["treatment_expected_variance_drop"],
                e["NTC_expected_shared_variance_drop"],
            )
            self.assertEqual(m_calc, e["m_star"])

    def test_end_to_end_audit_pilot_phase_classification(self):
        report = audit_pilot(
            v_treatment=np.full(5, 0.04),
            v_shared_ntc=0.02,
            delta_v_treatment=0.007,
            delta_v_shared_ntc=0.003,
            estimand_use="equivalence",
        )
        self.assertIn("Phase I", report["action_phase"]["phase"])
        self.assertEqual(report["crossover_panel_size_m_star"], 2)


if __name__ == "__main__":
    unittest.main()
