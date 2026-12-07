"""Admit and supervise one group of up to four independent numerical children."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

WIDTH = 4
GIB = 1024**3


def schedule(payload_bytes, completed, priority=None):
    """Prefer immediately available sources, then group similar input sizes."""
    if not completed <= payload_bytes.keys() or not set(priority or ()) <= payload_bytes.keys():
        raise ValueError("invalid sequence coverage")
    available = set(priority or ())
    ordered = sorted(payload_bytes.keys() - completed,
                     key=lambda sid: (sid not in available, payload_bytes[sid], sid))
    return [ordered[i:i + WIDTH] for i in range(0, len(ordered), WIDTH)]


def read_limit(path):
    value = path.read_text().strip()
    return None if value == "max" else int(value)


def observed_resources():
    """Read the visible cgroup v2 hierarchy, including its accessible ancestors."""
    cgroup = Path("/sys/fs/cgroup")
    lines = Path("/proc/self/cgroup").read_text().splitlines()
    relative, = (line[3:] for line in lines if line.startswith("0::"))
    if ".." in Path(relative).parts or not (cgroup / "cgroup.controllers").is_file():
        raise ValueError("effective cgroup hierarchy unavailable")
    leaf = (cgroup / relative.lstrip("/")).resolve(strict=True)
    if leaf != cgroup and cgroup not in leaf.parents:
        raise ValueError("invalid cgroup path")
    values = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    effective_cpu = len(os.sched_getaffinity(0))
    available = 1024 * int(values["MemAvailable"].split()[0])
    finite = []
    for path in (leaf, *leaf.parents):
        if path != cgroup and cgroup not in path.parents:
            break
        cpu_max = path / "cpu.max"
        if cpu_max.is_file():
            quota, period = cpu_max.read_text().split()
            if quota != "max":
                effective_cpu = min(effective_cpu, int(quota) // int(period))
        mem_max = path / "memory.max"
        if mem_max.is_file() and (limit := read_limit(mem_max)) is not None:
            finite.append(limit)
            available = min(available, max(0, limit - read_limit(path / "memory.current")))
    current = leaf / "memory.current"
    peak = leaf / "memory.peak"
    return {"effective_logical_cpus": effective_cpu, "available_memory_bytes": available,
            "visible_finite_memory_limits": finite, "cgroup": str(leaf),
            "cgroup_current_bytes": read_limit(current) if current.is_file() else None,
            "cgroup_lifetime_peak_bytes": read_limit(peak) if peak.is_file() else None}


def admit(group, resources, *, estimated_bytes, headroom_bytes, disk_needed, disk_free):
    if (not 1 <= len(group) <= WIDTH or len(set(group)) != len(group)
            or any(not re.fullmatch(r"[0-9]{4}", sid) for sid in group)):
        raise ValueError("a group needs one to four distinct sequences")
    if set(estimated_bytes) != set(group) or any(type(x) is not int or x <= 0 for x in estimated_bytes.values()):
        raise ValueError("positive memory estimate required for each sequence")
    if min(headroom_bytes, disk_needed, disk_free) < 0:
        raise ValueError("negative resource quantity")
    required_memory = sum(estimated_bytes.values()) + headroom_bytes
    if resources["effective_logical_cpus"] < len(group):
        raise RuntimeError("insufficient visible CPU capacity for the complete group")
    if resources["available_memory_bytes"] < required_memory:
        raise RuntimeError("insufficient available memory for the complete group")
    if disk_free < disk_needed:
        raise RuntimeError("insufficient available space for the complete group")
    return {"sequences": list(group), "estimated_worker_memory_bytes": estimated_bytes,
            "memory_headroom_bytes": headroom_bytes, "required_memory_bytes": required_memory,
            "required_disk_bytes": disk_needed, "observed_disk_free_bytes": disk_free, **resources}


@dataclass
class Child:
    sid: str
    process: subprocess.Popen
    stdout: Path
    started: str
    # Offset and latest event are per child; never load an entire log into the supervisor.
    log_offset: int = 0
    step: dict | None = None
    peak_rss_kib: int = 0
    ended: str | None = None


def now():
    return datetime.now(timezone.utc).isoformat()


def observe(child):
    if child.ended is None and child.process.poll() is not None:
        child.ended = now()
    status = Path("/proc") / str(child.process.pid) / "status"
    try:
        with status.open() as stream:
            for line in stream:
                if line.startswith("VmHWM:"):
                    child.peak_rss_kib = max(child.peak_rss_kib, int(line.split()[1]))
                    break
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    with child.stdout.open("rb") as stream:
        stream.seek(child.log_offset)
        while line := stream.readline(64 * 1024):
            if not line.endswith(b"\n"):
                if len(line) == 64 * 1024:
                    # Skip an overlong physical line without retaining or misparsing it.
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(64 * 1024)
                    if line.endswith(b"\n"):
                        child.log_offset = stream.tell()
                        continue
                break
            child.log_offset = stream.tell()
            try:
                event = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(event, dict) and event.get("sequence_id") == child.sid:
                child.step = event
    return {"sequence_id": child.sid, "pid": child.process.pid, "started": child.started,
            "ended_observed": child.ended, "exit_code": child.process.returncode,
            "observed_peak_rss_kib": child.peak_rss_kib or None, "step": child.step}


def run_group(group, output, command_for, *, estimates, headroom_bytes, disk_needed,
              resource_snapshot=observed_resources, sample_seconds=20):
    """Wait for every started child, retaining output and never repeating a failed group.

    command_for(sid, work_directory) returns the prepared isolated argv and environment.
    Scientific result and receipt verification are performed separately after real exits.
    """
    if sample_seconds <= 0:
        raise ValueError("positive sampling interval required")
    group = tuple(group)
    launch = admit(group, resource_snapshot(), estimated_bytes=estimates,
                   headroom_bytes=headroom_bytes, disk_needed=disk_needed,
                   disk_free=shutil.disk_usage(output.parent).free)
    output.mkdir(mode=0o700)
    children = []
    start = time.monotonic()
    with (output / "step-log.jsonl").open("x") as log:
        def emit(phase, **data):
            row = {"at": now(), "phase": phase, **data}
            line = json.dumps(row, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            os.fsync(log.fileno())
            print(line, flush=True)

        emit("admitted", **launch)
        try:
            for sid in group:
                root = output / sid
                root.mkdir(mode=0o700)
                argv, env = command_for(sid, root)
                stdout = root / "numeric.stdout"
                with stdout.open("xb") as out, (root / "numeric.stderr").open("xb") as err:
                    started = now()
                    proc = subprocess.Popen(argv, cwd=root, env=env, start_new_session=True,
                                            stdin=subprocess.DEVNULL, stdout=out, stderr=err)
                children.append(Child(sid, proc, stdout, started))
                emit("process_started", sequence_id=sid, pid=proc.pid, started=started)
            next_sample = start
            while any(child.process.poll() is None for child in children):
                if time.monotonic() >= next_sample:
                    emit("progress", sequences=[observe(child) for child in children],
                         resources=resource_snapshot(), elapsed_seconds=time.monotonic() - start)
                    next_sample = time.monotonic() + sample_seconds
                time.sleep(min(1, sample_seconds))
        except Exception as exc:
            emit("supervisor_error", error=type(exc).__name__, detail=str(exc), automatic_retry=False)
            raise
        finally:
            for child in children:
                child.process.wait()
            rows = [observe(child) for child in children]
            emit("exited", sequences=rows, elapsed_seconds=time.monotonic() - start,
                 all_children_exit_zero=len(rows) == len(group) and all(r["exit_code"] == 0 for r in rows),
                 independent_readback_pending=True, automatic_retry=False)
    if any(row["exit_code"] != 0 for row in rows):
        raise RuntimeError("group failed. Check the per-sequence exits and retained logs.")
    return rows
