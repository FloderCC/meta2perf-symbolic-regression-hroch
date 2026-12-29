"""Monitor forecasts must follow dependencies and refuse misleading success ETAs."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import monitor_job2 as monitor


def item(name, job, remaining, *, state="live_pending", dependencies=(), parents=(), kind="deap"):
    return dict(task=dict(id=name, kind=kind, depends_on=list(parents)), job=job,
                state=state, remaining=remaining, q=dict(dependencies=list(dependencies)))


class Job2MonitorTests(unittest.TestCase):
    def test_slurm_time_formats_and_partial_generation_rows(self):
        self.assertEqual(monitor.seconds("1:30"), 90)
        self.assertEqual(monitor.seconds("01:02:03"), 3723)
        self.assertEqual(monitor.seconds("2-22:56:29"), 255389)
        self.assertEqual(monitor.seconds("N/A"), 0)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "convergence.csv"
            path.write_text("generation,seconds\n1,1000\n2,10\n3,12\n4,14\n5,\n")
            generation, rate, first, measured = monitor.trace(path)
            self.assertEqual((generation, rate, first, measured), (4, 12, 1000, 1036))

    def test_total_eta_uses_parallel_work_and_queued_chains_then_finalization(self):
        rows = [item("a", "1", 3600, state="live_running"),
                item("b", "2", 7200, dependencies=["1"]),
                item("parallel", "3", 3600, state="live_running"),
                item("select", "4", 600, parents=["a", "b"], kind="select_deap"),
                item("collect", "5", 60, parents=["select", "parallel"], kind="collect")]
        eta, finish, issues = monitor.forecast(rows)
        self.assertEqual(finish["b"], 10800)
        self.assertEqual(eta, 11460)
        self.assertFalse(issues)

    def test_failure_blocks_eta_even_when_collector_is_already_running(self):
        rows = [item("failed_search", "1", 3600, state="oom_killed"),
                item("collect", "2", 60, state="live_running", kind="collect")]
        eta, _, issues = monitor.forecast(rows)
        self.assertIsNone(eta)
        self.assertIn("failed_search: oom_killed", issues)

    def test_missing_rates_and_dependency_cycles_do_not_produce_numeric_eta(self):
        missing = [item("search", "1", None), item("collect", "2", 60, parents=["search"], kind="collect")]
        self.assertIsNone(monitor.forecast(missing)[0])
        cycle = [item("search", "1", 20, dependencies=["2"]),
                 item("collect", "2", 30, dependencies=["1"], kind="collect")]
        self.assertIsNone(monitor.forecast(cycle)[0])

    def test_partial_array_completion_is_not_whole_array_completion(self):
        rows = [item("baseline_a", "500_0", 0, state="complete", kind="baseline"),
                item("baseline_b", "500_1", 30, kind="baseline"),
                item("collect", "2", 10, dependencies=["500"], kind="collect")]
        self.assertIsNone(monitor.forecast(rows)[0])
        rows[1]["state"] = "complete"
        self.assertEqual(monitor.forecast(rows)[0], 10)

    def test_deap_rate_borrowing_does_not_use_the_63_worker_pilot(self):
        def timed(name, cpus, rate, *, kind="deap"):
            return dict(task=dict(id=name, kind=kind, cpus=cpus, configuration="02"),
                        q=dict(state="PENDING", elapsed=999999), state="live_pending", rate=rate,
                        first=110 if rate else None, measured=0, actual=None, generation=0)
        rows = [timed("pilot", 63, 0.5), timed("production", 3, 10),
                timed("waiting", 3, None), timed("hroch_waiting", 1, None, kind="hroch")]
        monitor.estimate_work({"generations": 100, "hroch_seconds": 3600}, rows)
        self.assertEqual(rows[2]["remaining"], 2000)
        # A queued HROCH attempt gets no progress credit for an old run's elapsed time.
        self.assertEqual(rows[3]["remaining"], 7200)

    def test_read_only_snapshot_and_report_with_actual_study_ledger(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tasks = [dict(id="baseline_a", kind="baseline", cpus=1),
                     dict(id="deap_a", kind="deap", cpus=3, configuration="02"),
                     dict(id="deap_b", kind="deap", cpus=3, configuration="02"),
                     dict(id="selector", kind="select_deap", cpus=1, depends_on=["deap_a", "deap_b"]),
                     dict(id="hroch_a", kind="hroch", cpus=1)]
            plan = dict(tasks=tasks, fingerprint="scope", generations=100, hroch_seconds=3600)
            (root / "jobs.tsv").write_text("submitted_utc\tcomponent\tjob_id\tstudy_fingerprint\n" + "".join(
                f"2026-12-07T10:00:00+00:00\t{name}\t{index + 1}\tscope\n"
                for index, name in enumerate([task["id"] for task in tasks] + ["collect"])))
            baseline = root / "tasks/baseline_a"
            baseline.mkdir(parents=True)
            (baseline / "DONE").write_text("complete")
            (baseline / "run_config.json").write_text(json.dumps(dict(study_fingerprint="scope", status="complete",
                started_utc="2026-12-07T10:00:00+00:00", finished_utc="2026-12-07T10:00:10+00:00")))
            deap = root / "tasks/deap_a"
            deap.mkdir()
            (deap / "convergence.csv").write_text("generation,seconds\n1,1000\n" + "".join(f"{gen},10\n" for gen in range(2, 51)))
            queue = {str(index): dict(state="RUNNING" if index in (2, 5) else "PENDING", reason="case-hpc" if index in (2, 5) else "Dependency",
                                     elapsed=1800 if index == 5 else 100 if index == 2 else 0,
                                     dependencies=["2"] if index == 3 else ["3"] if index == 4 else ["4", "5"] if index == 6 else [])
                     for index in range(2, 7)}
            before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            with patch.object(monitor, "load", return_value=plan), redirect_stdout(io.StringIO()) as output:
                monitor.report(root, queue=queue)
            after = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            self.assertEqual(before, after)
            text = output.getvalue()
            self.assertIn("DEAP generations: 50/200 (25.0%)", text)
            self.assertIn("Estimated TOTAL time remaining:", text)
            self.assertNotIn("unavailable", text)
            self.assertIn("HROCH work is elapsed search budget", text)


if __name__ == "__main__":
    unittest.main()
