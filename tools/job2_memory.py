"""Read job cgroup memory once using separate, short-lived Slurm probe jobs."""
import json
import os
import getpass
import subprocess
import sys


NODE_PROBE = r'''
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

def read(path):
    try:
        return path.read_text().strip()
    except (OSError, ValueError):
        return None

def unescape(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match.group(1), 8)), value)

def mounts(proc):
    result = []
    for line in (read(proc / "self/mountinfo") or "").splitlines():
        left, right = line.split(" - ", 1)
        fields, filesystem = left.split(), right.split()
        if filesystem[0] == "cgroup2":
            kind = "v2"
        elif filesystem[0] == "cgroup" and "memory" in filesystem[2].split(","):
            kind = "v1"
        else:
            continue
        result.append((kind, unescape(fields[3]), Path(unescape(fields[4]))))
    return result

def job_groups(proc, wanted, uid):
    found = {}
    memory_mounts = mounts(proc)
    for pid in proc.iterdir():
        try:
            if not pid.name.isdigit() or pid.stat().st_uid != uid:
                continue
            for line in (read(pid / "cgroup") or "").splitlines():
                _, controllers, group = line.split(":", 2)
                kind = "v2" if not controllers else "v1" if "memory" in controllers.split(",") else None
                if kind is None:
                    continue
                match = re.search(r"(?:^|/)job_([0-9]+)(?:/|$)", group)
                if match:
                    job = match.group(1)
                    parent = group[:match.start(1)] + job
                else:
                    step = re.search(r"/step_[^/]+(?:/|$)", group)
                    if not step:
                        continue
                    parent, job = group[:step.start()], None
                    # Modern Slurm can use a SLUID instead of job_ID in paths.
                    # Read only the job identifier; never print process environments.
                    for entry in (pid / "environ").read_bytes().split(b"\0"):
                        key, _, value = entry.partition(b"=")
                        if key in (b"SLURM_JOB_ID", b"SLURM_JOBID"):
                            job = value.decode("ascii", errors="ignore")
                            break
                if job not in wanted:
                    continue
                for mount_kind, mount_root, mount_point in memory_mounts:
                    if mount_kind != kind:
                        continue
                    try:
                        relative = PurePosixPath(parent).relative_to(PurePosixPath(mount_root))
                    except ValueError:
                        continue
                    found[job] = (kind, mount_point.joinpath(*relative.parts))
        except (OSError, ValueError):
            continue
    return found

def number(path):
    try:
        return int(read(path))
    except (TypeError, ValueError):
        return None

def measure(proc, wanted, uid):
    groups, rows = job_groups(proc, wanted, uid), []
    for job in sorted(wanted, key=int):
        kind, directory = groups.get(job, (None, None))
        current = peak = None
        if directory is not None:
            current = number(directory / ("memory.current" if kind == "v2" else "memory.usage_in_bytes"))
            peak = number(directory / ("memory.peak" if kind == "v2" else "memory.max_usage_in_bytes"))
        rows.append(dict(job=job, current=current, peak=peak))
    return rows

if __name__ == "__main__":
    rows = measure(Path("/proc"), set(sys.argv[1:]), os.getuid())
    print("JOB2_MEMORY_JSON=" + json.dumps(rows))
'''


def gib(value):
    return "N/A" if value is None else f"{value / 1024**3:.3f}"


def main():
    result = subprocess.run(["squeue", "--noheader", "--array", "--user", os.environ.get("USER") or getpass.getuser(),
                             "--states=RUNNING", "--format=%i|%N|%m|%j"],
                            capture_output=True, text=True, check=True, timeout=20)
    groups = {}
    for line in result.stdout.splitlines():
        job, node, reserved, name = [field.strip() for field in line.split("|", 3)]
        if name.startswith("j2_") and job.isdigit():
            groups.setdefault(node, {})[job] = (reserved, name)
    if not groups:
        print("No running Job-2 jobs found.")
        return
    print("One separate probe per node; at most 1 CPU / 512 MiB / 1 minute.", flush=True)
    print(f"{'JobID':<9} {'Node':<12} {'Current GiB':>12} {'Peak GiB':>12} {'Reserved':>10}  Name", flush=True)
    # Force a new diagnostic allocation even if invoked from inside another job.
    connection_keys = {"SLURM_CONF", "SLURM_CONF_SERVER", "SLURM_CLUSTERS"}
    probe_environment = {key: value for key, value in os.environ.items()
                         if not key.startswith(("SLURM_", "SRUN_")) or key in connection_keys}
    for node, jobs in sorted(groups.items()):
        command = ["srun", "--partition=cpuPartition", "--nodes=1", "--nodelist=" + node, "--ntasks=1",
                   "--cpus-per-task=1", "--mem=512M", "--hint=nomultithread", "--time=00:01:00", "--immediate=5",
                   "--job-name=job2_memory_probe", "python3", "-", *jobs]
        try:
            probe = subprocess.run(command, input=NODE_PROBE, capture_output=True, text=True, timeout=80,
                                   env=probe_environment)
        except subprocess.TimeoutExpired:
            print(f"{node}: probe timed out; no training jobs were changed.")
            continue
        payload = next((line.partition("=")[2] for line in probe.stdout.splitlines() if line.startswith("JOB2_MEMORY_JSON=")), None)
        if probe.returncode or payload is None:
            print(f"{node}: could not read memory counters. " + (probe.stderr.strip() or "No probe data returned."))
            continue
        for row in json.loads(payload):
            reserved, name = jobs[row["job"]]
            print(f"{row['job']:<9} {node:<12} {gib(row['current']):>12} {gib(row['peak']):>12} {reserved:>10}  {name}")
    print("Current/peak are job cgroup charges, including workers, cache and kernel memory; not RSS sums.")
    print("N/A means the counter could not be read. Training settings and jobs are unchanged.")


if __name__ == "__main__":
    main()
