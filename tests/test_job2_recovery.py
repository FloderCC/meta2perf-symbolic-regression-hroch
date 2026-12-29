"""Recovery must preserve valid results, active jobs and frozen scientific settings."""
from __future__ import annotations

import csv
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from tools import recover_job2 as recovery
from src.experiments.grouped_cv.study import implementation_files, prepare
from src.experiments.grouped_cv.protocol import GROUPED_INPUT_ENV
from src.paths import SRC_DIR
from src.utils.artifact_integrity import code_fingerprint


def make_task(name, kind, **kwargs):
    return dict(id=name, kind=kind, node="case-hpc", cpus=3 if kind == "deap" else 1, **kwargs)


class Job2RecoveryTests(unittest.TestCase):
    def test_memory_units_and_oom_without_python_failure_marker(self):
        self.assertEqual(recovery.memory_in_gb("32G"), 32)
        self.assertEqual(recovery.memory_in_gb("8192M"), 8)
        self.assertEqual(recovery.memory_in_gb("8192"), 8)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "logs").mkdir()
            task = make_task("deap_all_f0_02", "deap")
            (root / "logs/deap_all_f0_02-21225.err").write_text(
                "error: Detected 1 oom_kill event in StepId=21225.0.\nsrun: Out Of Memory\n")
            plan = {"tasks": [task]}
            self.assertEqual(recovery.classify(root, plan, task, {task["id"]: "21225"}, {}),
                             ("oom_killed", "21225"))
            queue = {"21225": dict(state="RUNNING", reason="case-hpc", name="j2_" + task["id"])}
            self.assertEqual(recovery.classify(root, plan, task, {task["id"]: "21225"}, queue)[0], "live_running")

    def test_deap_retries_request_twenty_eight_days_without_changing_hroch_limit(self):
        root = Path("study")
        self.assertIn("--time=28-00:00:00", recovery.retry_command(root, make_task("deap_a", "deap"), 32))
        self.assertIn("--time=84:00:00", recovery.retry_command(root, make_task("hroch_a", "hroch"), 32))

    def test_latest_recovery_ledger_supersedes_original_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "recovery").mkdir()
            header = "submitted_utc\tcomponent\tjob_id\tstudy_fingerprint\n"
            (root / "jobs.tsv").write_text(header + "2026-12-03T20:00:00+00:00\tdeap_a\t1\tscope\n")
            (root / "recovery/jobs_later.tsv").write_text(
                "submitted_utc\tcomponent\tjob_id\taction\tstudy_fingerprint\n"
                "2026-12-04T10:00:00+00:00\tdeap_a\t2\tsubmit\tscope\n"
                "2026-12-04T10:01:00+00:00\tdeap_a\t2\tcancel\tscope\n")
            self.assertEqual(recovery.ledger_ids(root, {"fingerprint": "scope"}), {"deap_a": "2"})

    def test_shared_directory_failure_is_specific_and_before_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "logs").mkdir()
            task = make_task("hroch_positive_f0_original", "hroch")
            log = ("directory.mkdir(parents=True, exist_ok=True)\n"
                   f"FileExistsError: [Errno 17] File exists: {str(root / 'tasks')!r}\n")
            (root / "logs" / f"{task['id']}-21189.err").write_text(log)
            self.assertEqual(recovery.classify(root, {"tasks": [task]}, task, {task["id"]: "21189"}, {})[0],
                             "shared_directory_error")
            self.assertFalse(recovery.directory_creation_failure(root, task, log.replace(repr(str(root / "tasks")), "'unrelated.csv'")))
            directory = root / "tasks" / task["id"]
            directory.mkdir(parents=True)
            (directory / "run_config.json").write_text("{}")
            self.assertFalse(recovery.directory_creation_failure(root, task, log))

    def test_directory_creation_retries_transient_visibility_and_rejects_files(self):
        fake_path = unittest.mock.Mock()
        fake_path.mkdir.side_effect = [FileExistsError(), None]
        fake_path.exists.return_value = False
        fake_path.is_dir.side_effect = [False, True]
        with patch.object(recovery, "Path", return_value=fake_path), patch.object(recovery.time, "sleep") as sleep:
            recovery.ensure_directory("shared/tasks", attempts=2)
        self.assertEqual(fake_path.mkdir.call_count, 2)
        sleep.assert_called_once_with(2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tasks"
            path.write_text("must not be overwritten")
            with self.assertRaises(NotADirectoryError):
                recovery.ensure_directory(path)
            self.assertEqual(path.read_text(), "must not be overwritten")

    def test_namespace_failure_requires_the_specific_hroch_trace(self):
        hroch = make_task("hroch_a", "hroch")
        trace = ('File "/env/site-packages/HROCH/hroch.py", line 121, in __init__\n'
                 "    self.method = locals()[self.method_name]\nKeyError: 'equation_0_0'\n")
        self.assertTrue(recovery.hroch_namespace_failure(hroch, trace))
        self.assertFalse(recovery.hroch_namespace_failure(make_task("deap_a", "deap"), trace))
        self.assertFalse(recovery.hroch_namespace_failure(hroch, trace.replace("equation_0_0", "other_key")))
        self.assertFalse(recovery.hroch_namespace_failure(hroch, trace.replace("HROCH/hroch.py", "other.py")))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "logs").mkdir()
            (root / "logs/hroch_a-1.err").write_text(trace)
            plan = {"tasks": [hroch]}
            self.assertEqual(recovery.classify(root, plan, hroch, {"hroch_a": "1"}, {})[0], "hroch_namespace_error")
            queue = {"1": dict(state="RUNNING", reason="case-hpc")}
            self.assertEqual(recovery.classify(root, plan, hroch, {"hroch_a": "1"}, queue)[0], "live_running")

    def test_hroch_only_recovery_preserves_deap_selectors_and_uses_memory_lanes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "logs").mkdir()
            failed = [make_task(f"hroch_failed_{index}", "hroch") for index in range(3)]
            active = [make_task(f"hroch_active_{index}", "hroch") for index in range(6)]
            deap = [make_task("deap_live", "deap"), make_task("deap_queued", "deap")]
            selector = make_task("select_deap_live", "select_deap", depends_on=[task["id"] for task in deap])
            baseline = make_task("baseline_done", "baseline")
            tasks = failed + active + deap + [selector, baseline]
            plan = {"tasks": tasks, "fingerprint": "scope"}
            ids = {task["id"]: str(100 + index) for index, task in enumerate(tasks)}
            ids["collect"] = "500"
            states = {task["id"]: ("hroch_namespace_error", ids[task["id"]]) for task in failed}
            queue = {}
            for task in active + deap + [selector]:
                pending = task["id"] in {"deap_queued", "select_deap_live"}
                states[task["id"]] = ("live_pending" if pending else "live_running", ids[task["id"]])
                queue[ids[task["id"]]] = dict(state="PENDING" if pending else "RUNNING",
                                             name="j2_" + task["id"], reason="Dependency" if pending else "case-hpc", memory_gb=32)
                directory = root / "tasks" / task["id"]
                directory.mkdir(parents=True)
                (directory / "untouched.txt").write_text("preserved")
            states[baseline["id"]] = ("complete", ids[baseline["id"]])
            queue["500"] = dict(state="PENDING", name="j2_collect", reason="DependencyNeverSatisfied")
            for task in failed:
                directory = root / "tasks" / task["id"]
                directory.mkdir(parents=True)
                (directory / "FAILED").write_text("old failed attempt")
            commands = []
            def execute(command, **kwargs):
                if command[0] == "scancel":
                    self.assertEqual(command[1], "500", "Only the pending collector may be replaced")
                    return SimpleNamespace(returncode=0)
                self.assertEqual(command[0], "sbatch")
                if "--test-only" not in command:
                    commands.append(command)
                return SimpleNamespace(stdout=str(1000 + len(commands)), returncode=0)
            frozen = code_fingerprint(SRC_DIR, implementation_files())
            with patch.object(recovery, "queue_snapshot", side_effect=lambda: dict(queue)), \
                 patch.object(recovery.subprocess, "run", side_effect=execute), \
                 patch("tools.hroch_namespace_compat.check", return_value={"self_check": "passed"}), \
                 redirect_stdout(io.StringIO()):
                recovery.recover(root, plan, ids, queue, states, hroch_only=True)
                # All retries are now pending; another invocation must submit nothing.
                recovery.recover(root, plan, ids, queue, states, hroch_only=True)
            self.assertEqual(len(commands), 4)
            self.assertIn("--job-name=j2_collect_recovery", commands[-1])
            collector_dependency = next(value for value in commands[-1] if value.startswith("--dependency="))
            for task in failed + active + [selector]:
                self.assertIn(ids[task["id"]], collector_dependency.split(":"))
            searches = commands[:3]
            self.assertTrue(all("--cpus-per-task=1" in command and "--mem=32G" in command
                                and "--hroch-namespace-compat" in command[command.index("--wrap") + 1]
                                and "--resume-task" not in command[command.index("--wrap") + 1] for command in searches))
            # Six active HROCH jobs plus six DEAP lanes reserve 384 GiB.
            # Only two additional 32-GiB HROCH jobs can run inside 448 GiB.
            self.assertFalse(any(value.startswith("--dependency=") for value in searches[0]))
            self.assertFalse(any(value.startswith("--dependency=") for value in searches[1]))
            self.assertIn("--dependency=afterany:" + ids[failed[0]["id"]], searches[2])
            for task in active + deap + [selector]:
                self.assertEqual((root / "tasks" / task["id"] / "untouched.txt").read_text(), "preserved")
            self.assertEqual(code_fingerprint(SRC_DIR, implementation_files()), frozen)
            self.assertEqual(len(list((root / "recovery/archived").glob("*/FAILED"))), 3)

    def test_failed_hroch_self_check_submits_nothing_and_preserves_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = make_task("hroch_failed", "hroch")
            directory = root / "tasks" / task["id"]
            directory.mkdir(parents=True)
            (directory / "FAILED").write_text("preserved")
            plan = {"tasks": [task], "fingerprint": "scope"}
            with patch("tools.hroch_namespace_compat.check", side_effect=RuntimeError("check failed")), \
                 patch.object(recovery.subprocess, "run") as submit, redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "check failed"):
                    recovery.recover(root, plan, {task["id"]: "1"}, {},
                                     {task["id"]: ("hroch_namespace_error", "1")}, hroch_only=True)
            submit.assert_not_called()
            self.assertEqual((directory / "FAILED").read_text(), "preserved")
            self.assertFalse((root / "recovery").exists())

    def test_compute_wrapper_prepares_directories_and_calls_original_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = {"tasks": [make_task("hroch_a", "hroch")]}
            with patch.object(recovery, "load", return_value=plan), \
                 patch("src.experiments.grouped_cv.worker.run") as worker:
                recovery.run_frozen_task(root, "hroch_a")
                self.assertTrue((root / "tasks/hroch_a").is_dir())
                worker.assert_called_once_with(root, "hroch_a", resume=False)

    def test_compute_wrapper_runs_real_deap_in_a_fresh_process(self):
        (recovery.ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="recovery_smoke_", dir=recovery.ROOT / "tmp") as temporary:
            root = Path(temporary) / "study"
            with redirect_stdout(io.StringIO()):
                plan = prepare(root, generations=2, smoke=True)
            environment = dict(os.environ)
            environment.pop(GROUPED_INPUT_ENV, None)
            result = subprocess.run([sys.executable, str(recovery.ROOT / "tools/recover_job2.py"),
                                     "--study-dir", str(root), "--run-task", "deap_all_f0_02"],
                                    cwd=recovery.ROOT, env=environment, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-4000:])
            directory = root / "tasks/deap_all_f0_02"
            recovery.validate_completed(directory, plan)
            summary = json.loads((directory / "search_summary.json").read_text())
            self.assertEqual(summary["completed_generations"], 2)
            self.assertEqual(summary["actual_configuration"]["pop_size"], 12)

    def exercise_recovery(self, *, unresolved_hroch=False, directory_failure=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "logs").mkdir()
            tasks = [make_task(f"deap_{index}", "deap") for index in range(7)]
            hroch = make_task("hroch_active", "hroch")
            selector = make_task("select_deap_group", "select_deap", depends_on=[task["id"] for task in tasks])
            baseline = make_task("baseline_complete", "baseline")
            tasks += [hroch, selector, baseline]
            if unresolved_hroch or directory_failure:
                tasks.append(make_task("hroch_unknown", "hroch"))
            plan = {"tasks": tasks, "fingerprint": "test_scope"}
            ids = {task["id"]: str(100 + index) for index, task in enumerate(tasks)}
            ids["collect"] = "500"
            queue = {
                ids[hroch["id"]]: dict(state="RUNNING", name="j2_hroch_active", reason="case-hpc", memory_gb=8),
                ids[selector["id"]]: dict(state="PENDING", name="j2_select_deap_group", reason="DependencyNeverSatisfied"),
                "500": dict(state="PENDING", name="j2_collect", reason="DependencyNeverSatisfied"),
                "999": dict(state="RUNNING", name="unrelated_gpu_project", reason="xbox", memory_gb=8),
            }
            states = {task["id"]: ("oom_killed", ids[task["id"]]) for task in tasks if task["kind"] == "deap"}
            states[hroch["id"]] = ("live_running", ids[hroch["id"]])
            states[selector["id"]] = ("blocked_dependency", ids[selector["id"]])
            states[baseline["id"]] = ("complete", ids[baseline["id"]])
            if unresolved_hroch:
                states["hroch_unknown"] = ("terminated_or_untracked", ids["hroch_unknown"])
            elif directory_failure:
                states["hroch_unknown"] = ("shared_directory_error", ids["hroch_unknown"])
            for task in tasks:
                if task["kind"] == "deap":
                    directory = root / "tasks" / task["id"]
                    directory.mkdir(parents=True)
                    (directory / "run_config.json").write_text("{}")
            baseline_dir = root / "tasks" / baseline["id"]
            baseline_dir.mkdir(parents=True)
            (baseline_dir / "DONE").write_text("preserved")
            commands, cancelled = [], []
            def execute(command, **kwargs):
                if command[0] == "scancel":
                    cancelled.append(command[1])
                    return SimpleNamespace(returncode=0)
                self.assertEqual(command[0], "sbatch")
                if "--test-only" in command:
                    return SimpleNamespace(returncode=0)
                commands.append(command)
                return SimpleNamespace(stdout=str(1000 + len(commands)), returncode=0)
            fingerprint = code_fingerprint(SRC_DIR, implementation_files())
            with patch.object(recovery, "queue_snapshot", side_effect=lambda: dict(queue)), \
                 patch.object(recovery.subprocess, "run", side_effect=execute), redirect_stdout(io.StringIO()):
                recovery.recover(root, plan, ids, queue, states, parallel_deap=2,
                                 include_directory_errors=directory_failure)
            self.assertEqual(code_fingerprint(SRC_DIR, implementation_files()), fingerprint)
            self.assertEqual((baseline_dir / "DONE").read_text(), "preserved")
            self.assertNotIn(ids[hroch["id"]], cancelled)
            self.assertNotIn("999", cancelled)
            searches = [command for command in commands if "--job-name=j2_recover_deap_" in " ".join(command)]
            self.assertEqual(len(searches), 7)
            self.assertTrue(all("--mem=32G" in command and "--cpus-per-task=3" in command
                                and "--resume-task" in command[command.index("--wrap") + 1] for command in searches))
            # Two independent lanes: the third new search waits for the first.
            self.assertFalse(any(value.startswith("--dependency=") for value in searches[0]))
            self.assertIn("--dependency=afterany:" + ids["deap_0"], searches[2])
            self.assertIn("--dependency=afterany:" + ids["deap_1"], searches[3])
            if directory_failure:
                hroch_retries = [command for command in commands if "--job-name=j2_recover_hroch_unknown" in command]
                self.assertEqual(len(hroch_retries), 1)
                self.assertNotIn("--resume-task", hroch_retries[0][hroch_retries[0].index("--wrap") + 1])
            self.assertTrue(any("--dependency=afterok:" in value for command in commands for value in command))
            self.assertIn(str(100 + 8), cancelled)  # Only the blocked selector is replaced.
            self.assertEqual("500" in cancelled, not unresolved_hroch)
            collector_commands = [command for command in commands if "--job-name=j2_collect_recovery" in command]
            self.assertEqual(len(collector_commands), 0 if unresolved_hroch else 1)
            ledger = next((root / "recovery").glob("jobs_*.tsv"))
            with ledger.open(newline="") as handle:
                recorded = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual(sum(row["action"] == "submit" for row in recorded), len(commands))
            self.assertFalse((root / "recovery/submission_in_progress.json").exists())

    def test_oom_retries_preserve_active_jobs_and_rebuild_dependencies(self):
        self.exercise_recovery()

    def test_unexplained_hroch_failures_are_reported_and_do_not_get_retried(self):
        self.exercise_recovery(unresolved_hroch=True)

    def test_shared_directory_failures_are_recovered_together_with_oom(self):
        self.exercise_recovery(directory_failure=True)

    def test_uncertain_submission_cannot_be_duplicated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            journal = recovery.RecoveryJournal(root, {"fingerprint": "test"})
            with patch.object(recovery.subprocess, "run", return_value=SimpleNamespace(stdout="uncertain")):
                with self.assertRaisesRegex(RuntimeError, "Uncertain"):
                    journal.submit("deap_a", ["sbatch", "--parsable", "task.sbatch"])
            journal.close()
            with self.assertRaisesRegex(RuntimeError, "previous submission is uncertain"):
                recovery.RecoveryJournal(root, {"fingerprint": "test"})

    def test_partial_hroch_state_is_archived_without_deleting_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "tasks" / "hroch_a"
            directory.mkdir(parents=True)
            (directory / "run.log").write_text("old failed attempt")
            recovery.archive_partial(root, make_task("hroch_a", "hroch"))
            self.assertFalse(directory.exists())
            archived = list((root / "recovery/archived").glob("*/run.log"))
            self.assertEqual(len(archived), 1)
            self.assertEqual(archived[0].read_text(), "old failed attempt")


if __name__ == "__main__":
    unittest.main()
