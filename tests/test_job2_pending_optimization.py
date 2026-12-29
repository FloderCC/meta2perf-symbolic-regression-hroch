"""Pending-only changes must preserve training and bound simultaneous allocations."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import random
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from src.experiments.grouped_cv.settings import tasks
from tools import optimize_job2_pending as optimizer


def scenario():
    frozen = tasks()
    collector = dict(id="collect", kind="collect", cpus=1, node="case-hpc",
                     depends_on=[task["id"] for task in frozen if task["kind"] in {"hroch", "select_deap", "baseline"}])
    plan = dict(fingerprint="pending-test", tasks=frozen, generations=5000, hroch_seconds=259200)
    ids = {task["id"]: str(1000 + index) for index, task in enumerate(frozen + [collector])}
    rows = []
    for task in frozen + [collector]:
        kind, name = task["kind"], task["id"]
        running = ((kind == "deap" and task["population"] == "positive" and task["fold"] < 4)
                   or (kind == "hroch" and ((task["population"] == "positive" and task["fold"] < 4)
                                          or (task["population"] == "all" and task["fold"] < 3))))
        complete = kind == "baseline"
        state = "complete" if complete else "live_running" if running else "live_pending"
        q = {} if complete else dict(state="RUNNING" if running else "PENDING", reason=task["node"] if running else "Dependency",
            name="j2_collect_recovery" if kind == "collect" else "j2_recover_" + name,
            node=task["node"] if running else "", memory_gb=8 if kind in {"select_deap", "collect"} else 32,
            elapsed=100, limit=28 * 86400, dependencies=[], dependency_text="")
        remaining = {"deap": 300000, "hroch": 260000, "select_deap": 3600, "collect": 600, "baseline": 0}[kind]
        if running:
            remaining *= 0.6 + task["fold"] * 0.05
        rows.append(dict(task=task, job=ids[name], q=q, state=state, remaining=remaining))
    active_by_node = {node: [row["job"] for row in rows if row["state"] == "live_running" and row["task"]["node"] == node]
                      for node in optimizer.NODES}
    for row in rows:
        if row["state"] != "live_pending":
            continue
        success = [ids[parent] for parent in row["task"].get("depends_on", [])]
        resource = [] if success else active_by_node[row["task"]["node"]][:1]
        row["q"]["dependency_text"] = optimizer.expression(success, resource)
        row["q"]["dependencies"] = sorted(success + resource)
    return plan, rows, ids


@contextmanager
def controller_case():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        plan, rows, ids = scenario()
        (root / "study.json").write_text(json.dumps(plan))
        (root / "training_checkpoint.bin").write_bytes(b"preserved native and GP state")
        (root / "jobs.tsv").write_text("submitted_utc\tcomponent\tjob_id\tstudy_fingerprint\n" + "".join(
            f"2026-12-07T10:00:00+00:00\t{name}\t{job}\tpending-test\n" for name, job in ids.items()))
        queue = {row["job"]: deepcopy(row["q"]) for row in rows if row["q"]}
        queue["99999"] = dict(state="RUNNING", reason="case-hpc", name="another_project", memory_gb=16)
        case = SimpleNamespace(root=root, plan=plan, rows=rows, ids=ids, queue=queue, commands=[], update_calls=0,
                               fail_update=None, fail_release=False, fail_hold=None, hold_race=None)

        def execute(*args):
            case.commands.append(args)
            if args[0] == "uhold":
                job = args[1]
                if job == case.fail_hold:
                    raise RuntimeError("Injected hold failure")
                if job == case.hold_race:
                    queue[job]["state"] = "RUNNING"
                    queue[job]["node"] = next(row["task"]["node"] for row in rows if row["job"] == job)
                queue[job]["reason"] = "JobHeldUser"
            elif args[0] == "update":
                case.update_calls += 1
                if case.update_calls == case.fail_update:
                    raise RuntimeError("Injected update failure")
                values = dict(arg.split("=", 1) for arg in args[1:])
                for job in values["JobId"].split(","):
                    if queue[job]["state"] != "PENDING" or queue[job]["reason"] != "JobHeldUser":
                        raise AssertionError("Resource updates require a held pending job")
                    queue[job]["memory_gb"] = int(values["MinMemoryNode"]) / 1024
                    queue[job]["dependency_text"] = values["Dependency"]
                    success, resource = optimizer.dependency_sets(values["Dependency"])
                    queue[job]["dependencies"] = sorted(success | resource)
            elif args[0] == "release":
                if case.fail_release:
                    raise RuntimeError("Injected release failure")
                queue[args[1]]["reason"] = "Dependency"
            else:
                raise AssertionError(f"Unexpected control operation: {args}")

        def state(root, *, allowed_holds=()):
            refreshed = deepcopy(rows)
            for row in refreshed:
                row["q"] = deepcopy(queue.get(row["job"], {}))
                if row["state"] != "complete":
                    row["state"] = "live_" + row["q"]["state"].lower()
            return plan, refreshed, deepcopy(queue)

        with patch.object(optimizer, "load", return_value=plan), \
             patch.object(optimizer, "read_state", side_effect=state), \
             patch.object(optimizer, "live_queue", side_effect=lambda: deepcopy(queue)), \
             patch.object(optimizer, "control", side_effect=execute), redirect_stdout(io.StringIO()):
            yield case


class PendingOptimizationTests(unittest.TestCase):
    def test_scientific_success_edges_and_only_pending_memory_targets(self):
        plan, rows, ids = scenario()
        before = deepcopy(rows)
        changes, eta = optimizer.build_plan(plan, rows)
        self.assertEqual(rows, before)
        self.assertEqual(len(changes), 35)  # 18 DEAP, 6 HROCH, 10 selectors, collector.
        self.assertGreater(eta, 0)
        for item in changes:
            row = next(row for row in rows if row["job"] == item["job_id"])
            self.assertEqual(row["state"], "live_pending")
            self.assertEqual(item["new_memory_mib"], optimizer.TARGET_GIB[row["task"]["kind"]] * 1024)
            success, _ = optimizer.dependency_sets(item["new_dependency"])
            required = {ids[parent] for parent in row["task"].get("depends_on", [])
                        if next(other for other in rows if other["task"]["id"] == parent)["state"] != "complete"}
            self.assertEqual(success, required)
        self.assertTrue(any(item["modeled_start"] == 0 for item in changes))

    def test_actual_concurrency_bounds_survive_unrelated_duration_and_order_changes(self):
        plan, rows, _ = scenario()
        changes, _ = optimizer.build_plan(plan, rows)
        by_job = {row["job"]: row for row in rows}
        changes = {item["job_id"]: item for item in changes}
        for seed in range(25):
            rng = random.Random(seed)
            done = {row["job"] for row in rows if row["state"] == "complete"}
            running = {row["job"]: rng.uniform(1, 1000000) for row in rows if row["state"] == "live_running"}
            waiting, now = set(changes), 0.0
            while waiting or running:
                ready = [job for job in waiting if set().union(*optimizer.dependency_sets(changes[job]["new_dependency"])) <= done]
                rng.shuffle(ready)
                for job in ready:
                    waiting.remove(job)
                    running[job] = now + rng.uniform(1, 1000000)
                for node in optimizer.NODES:
                    jobs = [job for job in running if by_job[job]["task"]["node"] == node]
                    memory = sum(changes[job]["new_memory_mib"] / 1024 if job in changes else by_job[job]["q"]["memory_gb"] for job in jobs)
                    cores = sum(by_job[job]["task"]["cpus"] for job in jobs)
                    self.assertLessEqual(memory, 448)
                    self.assertLessEqual(cores, 63)
                self.assertTrue(running, "The resource graph must not deadlock")
                now = min(running.values())
                finished = {job for job, end in running.items() if end <= now}
                done.update(finished)
                running = {job: end for job, end in running.items() if job not in finished}

    def test_external_or_undeclared_success_dependencies_are_never_removed(self):
        plan, rows, _ = scenario()
        pending = next(row for row in rows if row["state"] == "live_pending" and row["task"]["kind"] == "deap")
        pending["q"]["dependency_text"] = "afterany:99999"
        with self.assertRaisesRegex(ValueError, "outside the study"):
            optimizer.build_plan(plan, rows)
        pending["q"]["dependency_text"] = "afterok:" + next(row["job"] for row in rows if row["state"] == "live_running")
        with self.assertRaisesRegex(ValueError, "undeclared success"):
            optimizer.build_plan(plan, rows)
        with self.assertRaisesRegex(ValueError, "Unsupported dependency"):
            optimizer.dependencies("afterany:1001?afterok:1002")

    def test_completed_marker_still_in_queue_keeps_its_live_allocation_tokens(self):
        plan, rows, _ = scenario()
        row = next(row for row in rows if row["state"] == "live_running")
        row["state"], row["remaining"] = "complete", 0
        changes, _ = optimizer.build_plan(plan, rows)
        # A DONE marker precedes Slurm releasing memory; reuse still needs its job edge.
        self.assertTrue(any(row["job"] in set().union(*optimizer.dependency_sets(item["new_dependency"])) for item in changes))

    def test_apply_preserves_all_running_allocations_other_projects_and_frozen_files(self):
        with controller_case() as case:
            active = {job: deepcopy(q) for job, q in case.queue.items() if q["state"] == "RUNNING"}
            files = {path.name: path.read_bytes() for path in case.root.iterdir() if path.is_file()}
            optimizer.apply(case.root)
            self.assertEqual({job: case.queue[job] for job in active}, active)
            for name, content in files.items():
                self.assertEqual((case.root / name).read_bytes(), content)
            self.assertFalse(any(q["reason"] == "JobHeldUser" for q in case.queue.values()))
            self.assertFalse((case.root / "recovery/pending_optimization_in_progress.json").exists())
            self.assertFalse((case.root / "recovery/LOCK").exists())
            self.assertTrue(all(command[0] in {"uhold", "update", "release"} for command in case.commands))
            self.assertEqual(optimizer.ledger_ids(case.root, case.plan), case.ids)

    def test_partial_update_failure_restores_original_memory_dependencies_and_holds(self):
        with controller_case() as case:
            before = deepcopy(case.queue)
            case.fail_update = 3
            with self.assertRaisesRegex(RuntimeError, "Injected update failure"):
                optimizer.apply(case.root)
            self.assertEqual(case.queue, before)
            self.assertFalse((case.root / "recovery/pending_optimization_in_progress.json").exists())

    def test_partial_hold_failure_releases_only_this_attempts_holds(self):
        with controller_case() as case:
            changes, _ = optimizer.build_plan(case.plan, case.rows)
            case.fail_hold = changes[3]["job_id"]
            before = deepcopy(case.queue)
            with self.assertRaisesRegex(RuntimeError, "Injected hold failure"):
                optimizer.apply(case.root)
            self.assertEqual(case.queue, before)
            self.assertFalse(any(command[0] == "update" for command in case.commands))

    def test_interrupted_release_is_completed_without_restoring_already_committed_limits(self):
        with controller_case() as case:
            case.fail_release = True
            with self.assertRaisesRegex(RuntimeError, "Injected release failure"):
                optimizer.apply(case.root)
            pointer = case.root / "recovery/pending_optimization_in_progress.json"
            self.assertEqual(json.loads(pointer.read_text())["phase"], "ready_to_release")
            changed = {job: q["memory_gb"] for job, q in case.queue.items() if q["state"] == "PENDING"}
            case.fail_release = False
            optimizer.recover_interrupted(case.root)
            self.assertEqual({job: case.queue[job]["memory_gb"] for job in changed}, changed)
            self.assertFalse(any(q["reason"] == "JobHeldUser" for q in case.queue.values()))
            self.assertFalse(pointer.exists())

    def test_job_start_race_aborts_without_resizing_the_newly_running_job(self):
        with controller_case() as case:
            changes, _ = optimizer.build_plan(case.plan, case.rows)
            case.hold_race = changes[0]["job_id"]
            with self.assertRaisesRegex(RuntimeError, "changed during holding"):
                optimizer.apply(case.root)
            self.assertEqual(case.queue[case.hold_race]["state"], "RUNNING")
            self.assertEqual(case.queue[case.hold_race]["memory_gb"], 32)
            self.assertFalse(any(command[0] == "update" for command in case.commands))
            self.assertFalse(any(q["reason"] == "JobHeldUser" for q in case.queue.values()))

    def test_abandoned_lock_requires_matching_owner_and_exited_local_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "recovery").mkdir()
            lock = root / "recovery/LOCK"
            owner = dict(pid=1234567, host=optimizer.socket.gethostname(), token="recorded-owner")
            receipt = dict(owner=owner)
            lock.write_text("unrelated recovery")
            with self.assertRaisesRegex(RuntimeError, "Another recovery"):
                optimizer.reclaim_optimizer_lock(root, receipt)
            lock.write_text(json.dumps(owner, sort_keys=True))
            with patch.object(optimizer.os, "name", "posix"), patch.object(optimizer.os, "kill") as probe:
                with self.assertRaisesRegex(RuntimeError, "still alive"):
                    optimizer.reclaim_optimizer_lock(root, receipt)
                self.assertTrue(lock.exists())
                probe.side_effect = ProcessLookupError()
                optimizer.reclaim_optimizer_lock(root, receipt)
            self.assertFalse(lock.exists())

    def test_read_state_refuses_preexisting_holds_and_identity_mismatches(self):
        plan, rows, _ = scenario()
        pending = next(row for row in rows if row["state"] == "live_pending")
        pending["q"]["reason"] = "JobHeldUser"
        with patch.object(optimizer, "load", return_value=plan), patch.object(optimizer, "live_queue", return_value={}), \
             patch.object(optimizer, "snapshot", return_value=(plan, rows)), patch.object(optimizer, "estimate_work"):
            with self.assertRaisesRegex(ValueError, "pre-existing hold"):
                optimizer.read_state(Path("unused"))
            pending["q"]["reason"] = "Dependency"
            pending["q"]["name"] = "another_project"
            with self.assertRaisesRegex(ValueError, "identity"):
                optimizer.read_state(Path("unused"))


if __name__ == "__main__":
    unittest.main()
