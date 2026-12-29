"""Memory probes must report whole job cgroups without adding shared worker RSS."""
import json
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import job2_memory as memory
from tools.job2_memory import NODE_PROBE, gib


class Job2MemoryTests(unittest.TestCase):
    def setUp(self):
        self.api = {"__name__": "test_probe"}
        exec(NODE_PROBE, self.api)

    def fixture(self, temporary, *, legacy=False):
        root = Path(temporary)
        proc, mount = root / "proc", root / "memory controller"
        (proc / "self").mkdir(parents=True)
        mount.mkdir()
        encoded = str(mount).replace(" ", "\\040")
        filesystem = "cgroup memory rw,memory" if legacy else "cgroup2 cgroup rw"
        (proc / "self/mountinfo").write_text(f"30 20 0:30 / {encoded} rw - {filesystem}\n")
        return proc, mount

    def process(self, proc, pid, path, *, legacy=False, job=None):
        directory = proc / str(pid)
        directory.mkdir()
        (directory / "cgroup").write_text(("7:memory:" if legacy else "0::") + path + "\n")
        if job:
            (directory / "environ").write_bytes(b"PRIVATE_TOKEN=never-print-this\0SLURM_JOB_ID=" + job.encode() + b"\0")

    def test_v2_counts_parent_and_workers_once_at_job_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc, mount = self.fixture(temporary)
            for pid in (101, 102, 103, 104):
                self.process(proc, pid, "/system.slice/slurmstepd.scope/job_21321/step_0/user/task_0")
            group = mount / "system.slice/slurmstepd.scope/job_21321"
            group.mkdir(parents=True)
            (group / "memory.current").write_text(str(5 * 1024**3))
            (group / "memory.peak").write_text(str(7 * 1024**3))
            rows = self.api["measure"](proc, {"21321"}, proc.stat().st_uid)
            self.assertEqual(rows, [dict(job="21321", current=5 * 1024**3, peak=7 * 1024**3)])
            self.assertEqual(gib(rows[0]["current"]), "5.000")

    def test_sluid_paths_use_only_job_identifier_from_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc, mount = self.fixture(temporary)
            self.process(proc, 101, "/system.slice/slurmstepd.scope/sEKNKTV3WPV500/step_0/user/task_0", job="21322")
            group = mount / "system.slice/slurmstepd.scope/sEKNKTV3WPV500"
            group.mkdir(parents=True)
            (group / "memory.current").write_text("4096")
            rows = self.api["measure"](proc, {"21322"}, proc.stat().st_uid)
            self.assertEqual(rows[0]["current"], 4096)
            self.assertIsNone(rows[0]["peak"])
            self.assertNotIn("never-print", json.dumps(rows))

    def test_v1_uses_hierarchical_job_memory_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc, mount = self.fixture(temporary, legacy=True)
            self.process(proc, 101, "/slurm/uid_0/job_21321/step_0/task_0", legacy=True)
            group = mount / "slurm/uid_0/job_21321"
            group.mkdir(parents=True)
            (group / "memory.usage_in_bytes").write_text("1024")
            (group / "memory.max_usage_in_bytes").write_text("2048")
            rows = self.api["measure"](proc, {"21321"}, proc.stat().st_uid)
            self.assertEqual(rows[0]["current"], 1024)
            self.assertEqual(rows[0]["peak"], 2048)

    def test_missing_counters_are_unavailable_not_zero_and_other_jobs_are_ignored(self):
        with tempfile.TemporaryDirectory() as temporary:
            proc, mount = self.fixture(temporary)
            self.process(proc, 101, "/system.slice/slurmstepd.scope/job_999/step_0/user/task_0")
            rows = self.api["measure"](proc, {"21321"}, proc.stat().st_uid)
            self.assertEqual(rows, [dict(job="21321", current=None, peak=None)])
            self.assertEqual(gib(None), "N/A")

    def test_driver_uses_separate_allocations_once_per_node_and_excludes_other_jobs(self):
        probes = []
        def execute(command, **kwargs):
            if command[0] == "squeue":
                return SimpleNamespace(stdout=("21321|case-hpc|32G|j2_recover_deap_a\n"
                    "21396|case-hpc|32G|j2_recover_hroch_a\n"
                    "21400|tars-hpc|32G|j2_recover_hroch_b\n"
                    "999|tars-hpc|16G|other_project\n"), returncode=0)
            self.assertEqual(command[0], "srun")
            self.assertNotIn("SLURM_JOB_ID", kwargs["env"])
            self.assertNotIn("SRUN_CPUS_PER_TASK", kwargs["env"])
            self.assertEqual(kwargs["env"]["SLURM_CONF"], "/cluster/slurm.conf")
            self.assertIn("--mem=512M", command)
            self.assertIn("--immediate=5", command)
            self.assertFalse(any(value.startswith("--jobid") for value in command))
            selected = command[command.index("python3") + 2:]
            self.assertNotIn("999", selected)
            probes.append(command)
            rows = [dict(job=job, current=1024**3, peak=2 * 1024**3) for job in selected]
            return SimpleNamespace(stdout="JOB2_MEMORY_JSON=" + json.dumps(rows), stderr="", returncode=0)
        with patch.dict(os.environ, {"SLURM_JOB_ID": "999", "SRUN_CPUS_PER_TASK": "63", "SLURM_CONF": "/cluster/slurm.conf"}), \
             patch.object(memory.subprocess, "run", side_effect=execute), redirect_stdout(io.StringIO()) as output:
            memory.main()
        self.assertEqual(len(probes), 2)
        self.assertIn("1.000", output.getvalue())
        self.assertNotIn("other_project", output.getvalue())


if __name__ == "__main__":
    unittest.main()
