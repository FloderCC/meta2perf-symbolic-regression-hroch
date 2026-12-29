import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.day_0.code.monitor_day0 import progress, slurm_states


class MonitorTests(unittest.TestCase):
    def test_eta_skips_startup_and_does_not_claim_failed_job_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "case-hpc/123"
            (run / "benchmark").mkdir(parents=True)
            path = run / "benchmark/generation_times.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["generation", "seconds"])
                writer.writeheader()
                writer.writerows([{"generation": 1, "seconds": 100},
                                  {"generation": 2, "seconds": 10},
                                  {"generation": 3, "seconds": 10}])
            now = time.time()
            os.utime(path, (now, now))
            job = {"node": "case-hpc", "job_id": "123", "generations": "100"}
            value = progress(root, job, "RUNNING", now)
            self.assertEqual(value[:3], (3, "DEAP 3/100", "~00:16:10"))
            self.assertFalse(value[4])
            failed = progress(root, job, "TIMEOUT", now)
            self.assertEqual(failed[0], 3)
            self.assertEqual(failed[2], "--")
            self.assertTrue(failed[4])
            os.utime(path, (now - 1000, now - 1000))
            self.assertEqual(progress(root, job, "RUNNING", now)[2], "recalculating")
            (run / "DONE").touch()
            self.assertEqual(progress(root, job, "COMPLETED", now)[:3], (100, "COMPLETED", "00:00:00"))

    def test_live_queue_overrides_accounting_lag(self):
        accounting = SimpleNamespace(returncode=0, stdout="123|PENDING|00:00:00\n124|OUT_OF_MEMORY|00:01:00\n")
        queue = SimpleNamespace(returncode=0, stdout="123|RUNNING|00:00:12\n")
        with patch("subprocess.run", side_effect=[accounting, queue]), \
             patch.object(os, "getuid", return_value=1000, create=True):
            states, errors = slurm_states(["123", "124"])
        self.assertEqual(states["123"], ("RUNNING", "00:00:12"))
        self.assertEqual(states["124"][0], "OUT_OF_MEMORY")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
