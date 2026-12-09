import unittest
from perturbdecide.cli import evaluate


class TestConfirmationInterface(unittest.TestCase):
    def test_ha1e_direction_resolves_count(self):
        actions = {str(i): ("within", "within", 1) for i in range(67)}
        actions["change"] = ("defer", "within", 1)
        result = evaluate(actions, "threshold", 0.25, target=0.01)
        self.assertAlmostEqual(result["unit_range_bound"], 1/68)
        self.assertAlmostEqual(result["directional_upper_bound"], 0.25/68)
        self.assertTrue(result["target_ruled_out"])

    def test_cd4_bound(self):
        actions = {str(i): ("equivalent", "equivalent", 1) for i in range(797)}
        for i in range(3):
            actions[f"change{i}"] = ("defer", "equivalent", 1)
        result = evaluate(actions, "equivalence", 0.25, target=0.01045828)
        self.assertAlmostEqual(result["directional_upper_bound"], 0.0005790723579538898)
        self.assertTrue(result["target_ruled_out"])

    def test_target_equal_to_bound_is_open(self):
        result = evaluate({"task": ("defer", "within", 1)}, "threshold", 0.25, target=0.25)
        self.assertFalse(result["target_ruled_out"])

    def test_reference_roster_and_gain(self):
        actions = {"A": ("within", "within", 1), "B": ("defer", "within", 1),
                   "C": ("outside", "outside", 1)}
        with self.assertRaises(ValueError):
            evaluate(actions, "threshold", 0.25, reference={"A": 0.05})
        result = evaluate(actions, "threshold", 0.25, reference={"A": 0.05, "B": 0.10, "C": 0.90})
        self.assertAlmostEqual(result["candidate_gain"], 0.05)
