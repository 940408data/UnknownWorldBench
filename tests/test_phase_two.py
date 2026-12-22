import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pvagentlab.oracle import Oracle
from pvagentlab.pv_replay import composition
from pvagentlab.science import generate_science, langmuir
from pvagentlab.phase_two_live import DecisionJournal
from pvagentlab.phase_two import summarize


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
        p = np.geomspace(0.03, 30, 50)
        np.testing.assert_allclose(langmuir(p, [1.2, 0.8], [0.4, 0.4]),
                                   langmuir(p, [2.0], [0.4]))
        for task in (task for task in self.tasks if task.family == "S1"):
            self.assertTrue(np.isfinite(task.truth).all())
            self.assertGreater(task.truth.min(), 0)
            self.assertNotIn(int(np.argmin(np.abs(task.truth - task.target))), task.initial)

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

    def test_journal_replay_checks_prompt_and_candidate(self):
        import hashlib
        prompt = "test prompt"
        entry = dict(prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
                     proposal=2, calls=[], card=None, fallback=False)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "decisions.json"
            path.write_text(json.dumps([entry]), encoding="utf-8")
            journal = DecisionJournal(path, "example", 19, None)
            self.assertEqual(journal({"prompt": prompt, "rank": [1, 2]}, 0), entry)
            with self.assertRaises(ValueError):
                journal({"prompt": "changed", "rank": [1, 2]}, 0)
            with self.assertRaises(ValueError):
                journal({"prompt": prompt, "rank": [1]}, 0)

    def test_s2_summary_counts_both_sides(self):
        rows = []
        for seed, correct in [(19, (True, True)), (43, (True, False))]:
            for side, value in enumerate(correct):
                rows.append(dict(family="S2", split="dev", group="G4", feedback="F1",
                                 unit="pair-0", task_id=f"pair-0-{side}", seed=seed,
                                 metrics=dict(auc=0.5, started_optimal=False,
                                              mechanism_correct=value)))
        summary = summarize(rows)["summaries"][0]
        self.assertEqual(summary["metrics"]["both_sides_correct"], 0.5)


if __name__ == "__main__":
    unittest.main()
