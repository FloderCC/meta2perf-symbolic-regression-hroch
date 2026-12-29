"""Verify SMT exclusion and allocation guards without a running Slurm controller."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.utils.slurm_resources import physical_cpu_selection


class SlurmResourcesTests(unittest.TestCase):
    def test_smt_siblings_are_not_counted_as_separate_cores(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for cpu in range(8):
                topology = root / f"cpu{cpu}" / "topology"
                topology.mkdir(parents=True)
                (topology / "physical_package_id").write_text("0")
                (topology / "core_id").write_text(str(cpu // 2))
            with patch("src.utils.slurm_resources.Path", return_value=root), \
                 patch("os.sched_getaffinity", return_value=set(range(8)), create=True), \
                 patch.dict(os.environ, {"SLURM_JOB_ID": "123", "SLURM_CPUS_PER_TASK": "4"}):
                cpus, hardware = physical_cpu_selection(3)
                self.assertEqual(cpus, [0, 2, 4])
                self.assertEqual(hardware["node_physical_cores"], 4)
                self.assertTrue(hardware["one_worker_per_physical_core"])
                with self.assertRaisesRegex(RuntimeError, "remain unused"):
                    physical_cpu_selection(4)
                with patch("os.sched_getaffinity", return_value={0, 1, 2, 3}, create=True):
                    with self.assertRaisesRegex(RuntimeError, "allocated physical cores"):
                        physical_cpu_selection(3)

    def test_real_timing_is_rejected_outside_slurm(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "inside Slurm"):
                physical_cpu_selection(1)


if __name__ == "__main__":
    unittest.main()
