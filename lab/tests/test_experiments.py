"""Integration checks for scientific reproducibility and safe resume."""

from __future__ import annotations

import copy
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from CVRP import load_instance
from CVRP.experiments.protocol import load_plan, make_selection, read_json
from CVRP.experiments.reporting import summarize
from CVRP.experiments.runner import (
    atomic_json, load_manifest, load_records, read_record, record_name, run_batch,
)

LAB = Path(__file__).resolve().parents[1]
CONFIG = LAB / "experiments/config.json"


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.output = self.root / "batch"
        self.plan = load_plan(CONFIG, "smoke", backend="python")

    def tearDown(self):
        self.temporary.cleanup()

    def run_batch(self, plan=None, output=None):
        return run_batch(plan or self.plan, output or self.output, progress=lambda message: None)

    def test_selection_reproduces_disjoint_stratified_sets(self):
        selected = read_json(CONFIG.parent / "selection.json")
        self.assertEqual(selected, make_selection(20261208))
        self.assertEqual((len(selected["train"]), len(selected["test"])), (5, 10))
        self.assertEqual(len(set(selected["train"] + selected["test"] + selected["debug"])), 16)
        self.assertEqual([(len(b["train"]), len(b["test"])) for b in selected["bands"]], [(1, 2)] * 5)
        for profile in ("smoke", "train", "test"):
            plan = load_plan(CONFIG, profile)
            self.assertTrue(all(run["instance"] in selected[plan["split"]] for run in plan["runs"]))
        final = load_plan(CONFIG, "test")
        self.assertEqual(len(final["runs"]), 400)
        self.assertTrue(all(run["budget"] == 100 * run["n"] for run in final["runs"]))

    def test_test_set_cannot_leak_into_training_or_use_short_budget(self):
        config = read_json(CONFIG)
        atomic_json(self.root / "selection.json", read_json(CONFIG.parent / "selection.json"))
        config["profiles"]["smoke"]["split"] = "test"
        atomic_json(self.root / "config.json", config)
        with self.assertRaisesRegex(ValueError, "reserved"):
            load_plan(self.root / "config.json", "smoke")
        config["profiles"]["test"]["budget_per_customer"] = 2
        atomic_json(self.root / "config.json", config)
        with self.assertRaisesRegex(ValueError, "100"):
            load_plan(self.root / "config.json", "test")

    def test_complete_run_resumes_without_evaluations_or_file_changes(self):
        first = self.run_batch()
        self.assertEqual(first["executed"], 4)
        before = {p.name: p.read_bytes() for p in (self.output / "runs").iterdir()}
        with patch("CVRP.experiments.runner.evaluate_optimizer", side_effect=AssertionError("must skip")):
            resumed = self.run_batch()
        self.assertEqual(resumed, {"executed": 0, "skipped": 4, "total": 4})
        self.assertEqual(before, {p.name: p.read_bytes() for p in (self.output / "runs").iterdir()})
        for record in load_records(self.output, load_manifest(self.output)):
            spec = record["spec"]
            self.assertEqual(record["evaluations"], spec["budget"])
            self.assertEqual(record["quality"], min(record["history"]))
            instance = load_instance(spec["instance"])
            self.assertEqual(record["quality"], instance.dynamic_programming_fitness(record["best_permutation"]))
            self.assertTrue(all(sum(instance.node_q[i] for i in route) <= instance.capacity
                                for route in instance.routes(record["best_permutation"])))

    def test_interrupt_preserves_completed_runs_and_resume_repeats_only_missing(self):
        from CVRP.experiments.runner import evaluate_optimizer
        calls = 0

        def interrupted(optimizer):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt
            return evaluate_optimizer(optimizer)

        with patch("CVRP.experiments.runner.evaluate_optimizer", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.run_batch()
        self.assertFalse((self.output / ".lock").exists())
        self.assertEqual(len(load_records(self.output, load_manifest(self.output))), 1)
        self.assertEqual(self.run_batch(), {"executed": 3, "skipped": 1, "total": 4})

    def test_changed_configuration_and_source_are_rejected_without_overwrite(self):
        self.run_batch()
        manifest = (self.output / "manifest.json").read_bytes()
        changed = copy.deepcopy(self.plan)
        changed["runs"][0]["seed"] += 1000
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_batch(changed)
        with patch("CVRP.experiments.runner.provenance", return_value={"source_sha256": "changed"}):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.run_batch()
        self.assertEqual(manifest, (self.output / "manifest.json").read_bytes())

    def test_corrupted_completed_result_is_rejected(self):
        self.run_batch()
        path = self.output / "runs" / record_name(self.plan["runs"][0])
        record = read_record(path)
        record["quality"] += 1
        atomic_json(path, record, compressed=True)
        with self.assertRaisesRegex(ValueError, "Invalid completed run"):
            self.run_batch()

    def test_existing_lock_and_unrelated_files_are_not_overwritten(self):
        self.output.mkdir()
        lock = self.output / ".lock"
        lock.write_text("another process")
        with self.assertRaisesRegex(ValueError, "locked"):
            self.run_batch()
        self.assertEqual(lock.read_text(), "another process")
        lock.unlink()
        unrelated = self.output / "important.txt"
        unrelated.write_text("keep")
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.run_batch()
        self.assertEqual(unrelated.read_text(), "keep")

    @unittest.skipUnless(importlib.util.find_spec("CVRP._cvrp_cpp"), "C++ extension unavailable")
    def test_cpp_and_python_reproduce_the_same_search(self):
        self.run_batch()
        native_plan = load_plan(CONFIG, "smoke", backend="cpp")
        native_output = self.root / "native"
        self.run_batch(native_plan, native_output)
        for spec in self.plan["runs"]:
            python = read_record(self.output / "runs" / record_name(spec))
            native = read_record(native_output / "runs" / record_name(spec))
            for key in ("history", "best_permutation", "quality", "evaluations"):
                self.assertEqual(python[key], native[key])

    def test_identical_seed_reproduces_history_and_permutation(self):
        self.run_batch()
        self.run_batch(output=self.root / "second")
        for spec in self.plan["runs"]:
            first = read_record(self.output / "runs" / record_name(spec))
            second = read_record(self.root / "second/runs" / record_name(spec))
            for key in ("history", "best_permutation", "quality", "evaluations"):
                self.assertEqual(first[key], second[key])

    def test_full_budget_on_training_instance_for_both_baselines(self):
        plan = copy.deepcopy(self.plan)
        plan["runs"] = [plan["runs"][0], plan["runs"][2]]
        for spec in plan["runs"]:
            spec["budget"] = 100 * spec["n"]
        self.run_batch(plan)
        for record in load_records(self.output, load_manifest(self.output)):
            self.assertEqual(record["evaluations"], 100 * record["spec"]["n"])

    def test_partial_report_uses_saved_data_and_marks_missing_runs(self):
        self.run_batch()
        for spec in self.plan["runs"][2:]:
            (self.output / "runs" / record_name(spec)).unlink()
        with patch("CVRP.experiments.runner.evaluate_optimizer", side_effect=AssertionError("report must not optimize")):
            result = summarize(self.output)
        self.assertFalse(result["complete"])
        with (self.output / "reports/summary.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["completed"] for row in rows], ["2", "0"])
        self.assertIn("PARTIAL", (self.output / "reports/README.md").read_text())
        self.assertTrue((self.output / "reports" / (self.plan["runs"][0]["instance"] + ".png")).exists())


if __name__ == "__main__":
    unittest.main()
