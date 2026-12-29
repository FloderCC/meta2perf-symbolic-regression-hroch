"""Validate physical-core allocations on Slurm nodes with SMT."""
from __future__ import annotations

import os
from pathlib import Path


def physical_cpu_selection(workers: int, *, smoke: bool = False) -> tuple[list[int], dict]:
    if workers < 1:
        raise ValueError("At least one worker is required")
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    groups, total_groups = {}, set()
    for cpu_path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        try:
            cpu = int(cpu_path.name[3:])
            topology = cpu_path / "topology"
            key = (int((topology / "physical_package_id").read_text()),
                   int((topology / "core_id").read_text()))
            total_groups.add(key)
            if cpu in allowed:
                groups.setdefault(key, []).append(cpu)
        except (OSError, ValueError):
            continue
    representatives = sorted(min(values) for values in groups.values())
    if not smoke:
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Run the timing test inside Slurm, not on the login node")
        if not representatives:
            raise RuntimeError("Cannot verify the physical-core topology from Linux sysfs")
        if workers > len(representatives):
            raise RuntimeError(f"Requested {workers} workers; allocated physical cores: {len(representatives)}")
        if workers > len(total_groups) - 1:
            raise RuntimeError("At least one physical core must remain unused")
        if int(os.environ.get("SLURM_CPUS_PER_TASK", "0")) < workers:
            raise RuntimeError("Worker count exceeds SLURM_CPUS_PER_TASK")
    cpus = representatives[:workers] if representatives else allowed[:workers]
    return cpus, {
        "os_logical_cpus": os.cpu_count(), "allocated_cpu_ids": allowed,
        "node_physical_cores": len(total_groups) or None,
        "allocated_physical_cores": len(representatives) or None,
        "selected_cpu_ids": cpus, "workers": workers,
        "one_worker_per_physical_core": bool(representatives),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node_name": os.environ.get("SLURMD_NODENAME"),
    }
