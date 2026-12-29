"""Checks for source-count correctness, SMT accounting and delivery guards."""
import json
import os
import tempfile
import unittest
import csv
import sys
from pathlib import Path
from unittest.mock import patch

from src.day_0.code.benchmark_deap import physical_cpu_selection
from src.day_0.code.collect_day0 import load_completed_run
from src.day_0.code import collect_day0
from src.day_0.code.prepare_day0 import ROOT, count_source, extract_codes, inventory


class Day0Tests(unittest.TestCase):
    def test_csv_counts_records_not_physical_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.csv"
            path.write_text('feature,target\n"first\nsecond",a\n\nthird,b\n', encoding="utf-8")
            self.assertEqual(count_source(path), (2, ["feature", "target"]))

    def test_missing_dataset_is_reported_without_claiming_availability(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = inventory(Path(directory), [("missing", [], "label")])
            self.assertEqual(rows[0]["status"], "error")
            self.assertEqual(rows[0]["n_rows"], "")

    def test_literal_mappings_include_only_three_inference_codes(self):
        codes = extract_codes(ROOT / "src/pipeline/build_meta_dataset.py")
        self.assertEqual(codes["inference_complexity"], [
            {"code": 0, "label": "O(log(m))"},
            {"code": 1, "label": "O(m)"},
            {"code": 2, "label": "O(n * m)"}])
        self.assertEqual(codes["regularization"][0], {"code": 0, "label": "None"})

    def test_smt_siblings_do_not_count_as_extra_physical_cores(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for cpu, core in enumerate([0, 1, 0, 1]):
                path = Path(directory) / f"cpu{cpu}"
                (path / "topology").mkdir(parents=True)
                (path / "topology/physical_package_id").write_text("0")
                (path / "topology/core_id").write_text(str(core))
                paths.append(path)
            with patch.object(Path, "glob", return_value=paths), \
                 patch.object(os, "sched_getaffinity", return_value={0, 1, 2, 3}, create=True), \
                 patch.dict(os.environ, {"SLURM_JOB_ID": "123", "SLURM_CPUS_PER_TASK": "2"}):
                selected, report = physical_cpu_selection(1)
                self.assertEqual(selected, [0])
                self.assertEqual(report["node_physical_cores"], 2)
                with self.assertRaisesRegex(RuntimeError, "one physical core"):
                    physical_cpu_selection(2)

    def test_collector_rejects_smoke_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "DONE").touch()
            (run / "inventory").mkdir()
            (run / "benchmark").mkdir()
            (run / "inventory/inventory.json").write_text(json.dumps({
                "location": "cluster", "all_raw_datasets_available": True}))
            (run / "benchmark/run_config.json").write_text(json.dumps({
                "smoke_test": True, "status": "complete"}))
            with self.assertRaisesRegex(ValueError, "Missing real timing"):
                load_completed_run(run, "case-hpc")

    def test_collector_uses_one_node_and_ignores_the_other_node(self):
        with tempfile.TemporaryDirectory() as directory:
            day0 = Path(directory)
            run_paths = []
            for node in ("case-hpc", "tars-hpc"):
                run = day0 / "results" / node / "123"
                (run / "inventory").mkdir(parents=True)
                (run / "benchmark").mkdir()
                (run / "DONE").touch()
                (run / "benchmark/DONE").touch()
                audit = {"location": "cluster", "all_raw_datasets_available": True,
                         "meta_dataset_sha256": "test-data", "descriptor_source_sha256": "test-code",
                         "datasets": [{"dataset": "fixture", "domain": "other", "n_rows": 20, "size_bytes": 100}],
                         "available_count": 65, "hostname": node, "created_utc": "test-time", "slurm_job_id": "123"}
                benchmark = {"smoke_test": False, "status": "complete", "hostname": node,
                             "gp_context": {"data_sha256": "test-data"}, "benchmark_config": {"pop_size": 2500},
                             "versions": {}, "engine_sha256": "test-engine", "train_rows": 100, "test_rows": 25}
                (run / "inventory/inventory.json").write_text(json.dumps(audit))
                (run / "benchmark/run_config.json").write_text(json.dumps(benchmark))
                for filename in ("datasets.csv", "descriptor_codes.md", "descriptor_codes.csv"):
                    (run / "inventory" / filename).write_text("fixture\n")
                row = {"workers": 63, "generations": 100, "seconds_per_generation_mean": 1,
                       "seconds_per_generation_median": 1, "seconds_per_generation_last_window_mean": 1}
                with (run / "benchmark/timing_summary.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=row)
                    writer.writeheader()
                    writer.writerow(row)
                run_paths.append(run)
            with patch.object(collect_day0, "DAY0", day0), patch.object(sys, "argv", [
                    "collect_day0", "--node", "case-hpc", "--run-dir", str(run_paths[0])]):
                collect_day0.main()
            manifest = json.loads((day0 / "to_mario/delivery_manifest.json").read_text())
            self.assertEqual(manifest["status"], "ready_for_supervisor")
            self.assertEqual(list(manifest["cluster_runs"]), ["case-hpc"])
            with (day0 / "to_mario/deap_timing.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 1)
            # A failed unrelated tars job must not be required by the case delivery.
            changed_path = run_paths[1] / "benchmark/run_config.json"
            changed_path.write_text("invalid JSON from an unrelated job")
            (run_paths[1] / "FAILED").touch()
            with patch.object(collect_day0, "DAY0", day0), patch.object(sys, "argv", [
                    "collect_day0", "--node", "case-hpc", "--run-dir", str(run_paths[0])]):
                collect_day0.main()
            # Still reject a mismatch inside the selected job itself.
            selected_path = run_paths[0] / "benchmark/run_config.json"
            selected = json.loads(selected_path.read_text())
            selected["gp_context"]["data_sha256"] = "different-input"
            selected_path.write_text(json.dumps(selected))
            with patch.object(collect_day0, "DAY0", day0), patch.object(sys, "argv", [
                    "collect_day0", "--node", "case-hpc", "--run-dir", str(run_paths[0])]):
                with self.assertRaisesRegex(ValueError, "different meta-datasets"):
                    collect_day0.main()


if __name__ == "__main__":
    unittest.main()
