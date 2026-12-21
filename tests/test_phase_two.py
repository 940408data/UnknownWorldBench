import json
import unittest
from pathlib import Path

import numpy as np

from pvagentlab.oracle import Oracle
from pvagentlab.pv_replay import composition
from pvagentlab.science import generate_science, langmuir


class PhaseTwoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(Path("configs/phase_two.json").read_text(encoding="utf-8"))
        cls.tasks = list(generate_science(cls.config))

    def test_science_families_and_paired_start(self):
        s1 = [task for task in self.tasks if task.family == "S1"]
        s2 = [task for task in self.tasks if task.family == "S2"]
        null = [task for task in self.tasks if task.family == "N"]
        self.assertEqual((len(s1), len(s2), len(null)), (6, 8, 4))
        for left, right in zip(s2[::2], s2[1::2], strict=True):
            self.assertEqual(left.initial, right.initial)
            self.assertEqual(left.x.tolist(), right.x.tolist())
            np.testing.assert_allclose(left.observed - left.truth, right.observed - right.truth)
            self.assertLess(np.linalg.norm(np.array(left.reference["separation_sigma"])[list(left.initial)]), 0.5)
            self.assertGreaterEqual(max(left.reference["separation_sigma"]), 10)

    def test_langmuir_limits_and_s1_target(self):
        self.assertEqual(langmuir(np.array([0.0]), [1.0], [2.0])[0], 0)
        self.assertAlmostEqual(langmuir(np.array([1e12]), [1.0], [2.0])[0], 1.0)
        for task in (task for task in self.tasks if task.family == "S1"):
            self.assertTrue(np.isfinite(task.truth).all())
            self.assertGreater(task.truth.min(), 0)
            self.assertGreaterEqual(float(np.min(np.abs(task.truth - task.target))), 0)

    def test_oracle_fixed_permuted_feedback(self):
        x = np.arange(8, dtype=float)[:, None]
        truth = np.arange(8, dtype=float)
        mapped = truth.copy()
        mapped[[5, 6, 7]] = truth[[7, 5, 6]]
        oracle = Oracle(x, truth, (0, 1), 3, feedback_values=mapped)
        oracle.initialize((0, 1))
        self.assertEqual(oracle.query([5]), [(5, 7.0)])
        self.assertEqual(oracle.query([6]), [(6, 5.0)])

    def test_composition_fractions(self):
        row = {
            "Perovskite_composition_perovskite_ABC3_structure": "True",
            "Perovskite_composition_a_ions": "FA; MA",
            "Perovskite_composition_a_ions_coefficients": "0.8; 0.2",
            "Perovskite_composition_b_ions": "Pb",
            "Perovskite_composition_b_ions_coefficients": "1",
            "Perovskite_composition_c_ions": "Br; I",
            "Perovskite_composition_c_ions_coefficients": "0.6; 2.4",
        }
        self.assertEqual(composition(row), (0.0, 0.8, 0.2, 0.2, 0.8))


if __name__ == "__main__":
    unittest.main()
