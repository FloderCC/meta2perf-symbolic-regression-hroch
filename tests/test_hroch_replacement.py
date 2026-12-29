"""Explicit HROCH replacement must preserve corrected jobs and other experiments."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import recover_job2 as recovery


@contextmanager
def replacement_case():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "logs").mkdir()
        tasks = [dict(id=name, kind=kind, node="case-hpc", cpus=3 if kind == "deap" else 1)
                 for name, kind in [("hroch_old_a", "hroch"), ("hroch_old_b", "hroch"),
                                    ("hroch_fixed", "hroch"), ("deap_preserved", "deap"),
                                    ("select_deap_preserved", "select_deap"), ("baseline_complete", "baseline")]]
        tasks[4]["depends_on"] = ["deap_preserved"]
        plan = {"fingerprint": "replacement-test", "tasks": tasks}
        ids = {task["id"]: str(100 + index) for index, task in enumerate(tasks)}
        ids["collect"] = "500"
        header = "submitted_utc\tcomponent\tjob_id\tstudy_fingerprint\n"
        (root / "jobs.tsv").write_text(header + "".join(
            f"2026-12-04T10:00:00+00:00\t{key}\t{job_id}\treplacement-test\n" for key, job_id in ids.items()))
        queue = {ids[task["id"]]: dict(state="PENDING" if task["kind"] == "select_deap" else "RUNNING",
                                       reason="Dependency" if task["kind"] == "select_deap" else "case-hpc",
                                       name="j2_" + task["id"], memory_gb=32)
                 for task in tasks if task["kind"] != "baseline"}
        queue["500"] = dict(state="PENDING", reason="Dependency", name="j2_collect_recovery", memory_gb=8)
        queue["999"] = dict(state="RUNNING", reason="xbox", name="another_project", memory_gb=16)
        for task in tasks:
            directory = root / "tasks" / task["id"]
            directory.mkdir(parents=True)
            (directory / "untouched.txt").write_text(task["id"])
        (root / "tasks/baseline_complete/DONE").write_text("preserved")
        case = SimpleNamespace(root=root, plan=plan, ids=ids, queue=queue, cancelled=[], submitted=[],
                               cancel_finishes=True, output=io.StringIO())
        def execute(command, **kwargs):
            if command[:3] == ["scontrol", "write", "batch_script"]:
                job_id = command[3]
                task = next(task for task in tasks if ids[task["id"]] == job_id)
                script = f"python tools/recover_job2.py --study-dir {root} --run-task {task['id']}"
                if task["id"] == "hroch_fixed":
                    script += " --hroch-namespace-compat"
                return SimpleNamespace(returncode=0, stdout=script)
            if command[0] == "scancel":
                job_id = command[1]
                case.cancelled.append(job_id)
                if case.cancel_finishes or job_id == "500":
                    queue.pop(job_id, None)
                else:
                    queue[job_id]["state"] = "COMPLETING"
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if command[0] != "sbatch":
                raise AssertionError(f"Unexpected command: {command}")
            if "--test-only" in command:
                return SimpleNamespace(returncode=0)
            case.submitted.append(command)
            job_id = str(1000 + len(case.submitted))
            name = next(item.split("=", 1)[1] for item in command if item.startswith("--job-name="))
            queue[job_id] = dict(state="PENDING", reason="Dependency", name=name, memory_gb=32)
            return SimpleNamespace(returncode=0, stdout=job_id)
        with patch.object(recovery, "queue_snapshot", side_effect=lambda: dict(queue)), \
             patch.object(recovery, "load", return_value=plan), \
             patch.object(recovery, "validate_completed", return_value={"status": "complete"}), \
             patch.object(recovery.subprocess, "run", side_effect=execute), \
             patch.object(recovery.time, "sleep"), \
             patch("tools.hroch_namespace_compat.check", return_value={"self_check": "passed"}) as check, \
             redirect_stdout(case.output):
            case.check = check
            yield case


class HrochReplacementTests(unittest.TestCase):
    def test_only_selected_unpatched_jobs_restart_and_collector_is_reconnected(self):
        with replacement_case() as case:
            recovery.replace_unpatched_hroch(case.root, case.plan, ["100", "101"])
            self.assertEqual(set(case.cancelled), {"100", "101", "500"})
            self.assertEqual(len(case.submitted), 3)
            searches = case.submitted[:2]
            self.assertEqual({next(item for item in command if item.startswith("--job-name=")) for command in searches},
                             {"--job-name=j2_recover_hroch_old_a", "--job-name=j2_recover_hroch_old_b"})
            self.assertTrue(all("--hroch-namespace-compat" in command[command.index("--wrap") + 1] for command in searches))
            self.assertIn("--job-name=j2_collect_recovery", case.submitted[-1])
            dependency = next(item for item in case.submitted[-1] if item.startswith("--dependency="))
            self.assertEqual(set(dependency.split(":")[1:]), {"1001", "1002", "102", "104"})
            for name in ("hroch_fixed", "deap_preserved", "select_deap_preserved", "baseline_complete"):
                self.assertEqual((case.root / "tasks" / name / "untouched.txt").read_text(), name)
            self.assertIn("999", case.queue)
            self.assertEqual(len(list((case.root / "recovery/archived").glob("*/untouched.txt"))), 2)
            # Repeating the original IDs preserves their newer submitted attempts.
            recovery.replace_unpatched_hroch(case.root, case.plan, ["100", "101"])
            self.assertEqual(len(case.submitted), 3)
            self.assertEqual(len(case.cancelled), 3)

    def test_corrected_hroch_and_non_hroch_ids_cannot_be_cancelled(self):
        with replacement_case() as case:
            recovery.replace_unpatched_hroch(case.root, case.plan, ["102"])
            with self.assertRaisesRegex(ValueError, "not a current HROCH attempt"):
                recovery.replace_unpatched_hroch(case.root, case.plan, ["100", "103"])
            with self.assertRaisesRegex(ValueError, "not a current HROCH attempt"):
                recovery.replace_unpatched_hroch(case.root, case.plan, ["999"])
            self.assertFalse(case.cancelled)
            self.assertFalse(case.submitted)
            case.check.assert_not_called()

    def test_dry_run_changes_no_files_and_cancels_nothing(self):
        with replacement_case() as case:
            before = {path.relative_to(case.root): path.read_bytes() for path in case.root.rglob("*") if path.is_file()}
            recovery.replace_unpatched_hroch(case.root, case.plan, ["100", "101"], dry_run=True)
            after = {path.relative_to(case.root): path.read_bytes() for path in case.root.rglob("*") if path.is_file()}
            self.assertEqual(after, before)
            self.assertFalse(case.cancelled)
            self.assertFalse(case.submitted)
            case.check.assert_not_called()

    def test_preflight_failure_preserves_running_jobs_and_native_state(self):
        with replacement_case() as case:
            case.check.side_effect = RuntimeError("compatibility failed")
            with self.assertRaisesRegex(RuntimeError, "compatibility failed"):
                recovery.replace_unpatched_hroch(case.root, case.plan, ["100"])
            self.assertFalse(case.cancelled)
            self.assertFalse(case.submitted)
            self.assertTrue((case.root / "tasks/hroch_old_a/untouched.txt").exists())

    def test_incomplete_cancellation_preserves_files_and_can_be_recovered_later(self):
        with replacement_case() as case:
            case.cancel_finishes = False
            with self.assertRaisesRegex(RuntimeError, "still stopping"):
                recovery.replace_unpatched_hroch(case.root, case.plan, ["100"])
            self.assertEqual(case.cancelled, ["100"])
            self.assertFalse(case.submitted)
            self.assertTrue((case.root / "tasks/hroch_old_a/untouched.txt").exists())
            record = json.loads((case.root / "recovery/replacements/100.json").read_text())
            self.assertEqual(record["job_id"], "100")
            case.queue.pop("100")
            recovery.replace_unpatched_hroch(case.root, case.plan, ["100"])
            self.assertEqual(len(case.submitted), 2)  # One selected HROCH and its collector.
            self.assertNotIn("101", case.cancelled)
            self.assertTrue((case.root / "tasks/hroch_old_b/untouched.txt").exists())


if __name__ == "__main__":
    unittest.main()
