"""Comparison reports support black-box-only and two-prototype plans."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

from CVRP.experiments.protocol import digest
from CVRP.experiments.runner import atomic_json

script = Path(__file__).resolve().parents[1] / "experiments/compare_training.py"
spec = importlib.util.spec_from_file_location("training_comparison", script)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


class TrainingComparisonTests(unittest.TestCase):
    def make_batch(self, root, costs, *, incomplete=False, profile="train"):
        batch = Path(root)
        report = batch / "reports"
        report.mkdir()
        algorithms = list(costs)
        plan = {
            "profile": profile, "split": profile,
            "runs": [{"instance": "toy", "algorithm": name} for name in algorithms],
            "config": {"algorithms": [
                {"id": name, "parameters": {}, "seeds": [index]}
                for index, name in enumerate(algorithms)
            ]},
        }
        identity = {"plan": plan, "provenance": {"git_revision": "test-commit"}}
        atomic_json(batch / "manifest.json", {
            "schema_version": 1, "identity": identity, "fingerprint": digest(identity),
        })
        with (report / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "instance", "algorithm", "completed", "planned", "mean_Q_B",
            ])
            writer.writeheader()
            for name, cost in costs.items():
                writer.writerow({"instance": "toy", "algorithm": name,
                                 "completed": 0 if incomplete and name == algorithms[-1] else 1,
                                 "planned": 1, "mean_Q_B": cost})
        return batch

    def test_black_box_only_report_and_improvement_sign(self):
        with tempfile.TemporaryDirectory() as root:
            batch = self.make_batch(root, {
                "baseline": 100, "single-inversion": 90,
                "mixed-random": 110, "mixed-best": 80,
            })
            document = comparison.export_comparison(batch).read_text(encoding="utf-8")
            with (batch / "reports/comparison.csv").open(newline="", encoding="utf-8") as stream:
                rows = {row["algorithm"]: row for row in csv.DictReader(stream)}
            self.assertEqual(float(rows["mixed-best"]["improvement_vs_baseline_pct"]), 20)
            self.assertEqual(float(rows["mixed-random"]["improvement_vs_baseline_pct"]), -10)
            self.assertNotIn("improvement_vs_greedy_ea_pct", rows["baseline"])
            self.assertNotIn("greedy-ea", document)
            self.assertIn("+20.00", document)
            self.assertTrue((batch / "reports/comparison.png").is_file())

    def test_two_prototypes_and_fixed_reference_remain_available(self):
        with tempfile.TemporaryDirectory() as root:
            batch = self.make_batch(root, {
                "baseline": 100, "greedy-ea": 80, "fixed-step": 90, "adaptive-step": 72,
            })
            document = comparison.export_comparison(batch).read_text(encoding="utf-8")
            with (batch / "reports/comparison.csv").open(newline="", encoding="utf-8") as stream:
                rows = {row["algorithm"]: row for row in csv.DictReader(stream)}
            self.assertAlmostEqual(float(rows["adaptive-step"]["improvement_vs_greedy_ea_pct"]), 10)
            self.assertAlmostEqual(float(rows["adaptive-step"]["improvement_vs_fixed_step_pct"]), 20)
            self.assertIn("К greedy-ea, %", document)
            self.assertIn("Адаптивный и фиксированный варианты", document)

    def test_partial_summary_does_not_overwrite_report(self):
        with tempfile.TemporaryDirectory() as root:
            batch = self.make_batch(root, {"baseline": 100, "mixed-best": 80}, incomplete=True)
            target = batch / "reports/COMPARISON.md"
            target.write_text("previous complete report", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "all planned runs"):
                comparison.export_comparison(batch)
            self.assertEqual(target.read_text(encoding="utf-8"), "previous complete report")

    def test_test_report_describes_held_out_data(self):
        with tempfile.TemporaryDirectory() as root:
            batch = self.make_batch(root, {"baseline": 100, "mixed-best": 80}, profile="test")
            document = comparison.export_comparison(batch).read_text(encoding="utf-8")
            self.assertIn("отложенная тестовая выборка", document)
            self.assertNotIn("Тренировочная выборка используется", document)


if __name__ == "__main__":
    unittest.main()
