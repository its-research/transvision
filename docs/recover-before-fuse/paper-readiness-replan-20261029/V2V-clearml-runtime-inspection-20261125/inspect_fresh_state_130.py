"""Bounded read-only inspection of three explicitly requested live checkers.

Run only on 10.100.34.130 through ClearML. The target cache is bind-mounted
read-only at /inspection-cache; --pid=host exposes process counters. No signals,
ptrace, environment reads, database writes, GPU calls or experiment recomputation.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import re
import sqlite3
import stat
import time


TARGET_TASK = "663ee16c68c6493c8ba58ba3a5a986ac"
CACHE_NAME = "v2v-independent-raw-factor-w72paa90"
ROOT = Path("/inspection-cache") / CACHE_NAME
EXPECTED = {
    50: "50059c4aa03f4cbd3a78c2e652c2ac6491a3b3039750b287dd190adc5e53d007",
    59: "dfeb5ed4f9dc0f8fa86f89b1f6b722dc4595b7e7ca7bdaca6b4ae1c492f7abc9",
    68: "9e717766071e947474a37c5eeb67c938959c4723f3b813ba4b88e43d80b8909e",
}
TICKS = os.sysconf("SC_CLK_TCK")
MARKER = "V2V_READONLY_130 "


def emit(kind, **record):
    print(MARKER + json.dumps(dict(kind=kind, observed_at=datetime.now(timezone.utc).isoformat(),
                                   target_task=TARGET_TASK, **record), sort_keys=True), flush=True)


def regular(path, limit=None):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not path.resolve().is_relative_to(ROOT):
        raise ValueError("Target must be a regular file inside the pinned cache")
    if limit is not None and info.st_size > limit:
        raise ValueError("Small evidence file exceeds bound")
    return info


def small_json(path):
    regular(path, 131072)
    return json.loads(path.read_bytes())


def locate(unit):
    matches = []
    for directory in ROOT.glob("unit%d-*" % unit):
        if directory.is_symlink() or not directory.is_dir():
            continue
        if not re.fullmatch(r"unit%d-[A-Za-z0-9_]+" % unit, directory.name):
            continue
        binding = small_json(directory / "fresh_state" / "binding.json")
        expected_db = "/clearml_agent_cache/%s/%s/sequence.sqlite" % (CACHE_NAME, directory.name)
        if binding.get("database") != expected_db or binding.get("database_sha256") != EXPECTED[unit]:
            raise ValueError("Target binding differs")
        matches.append((directory, binding))
    if len(matches) != 1:
        raise ValueError("Expected exactly one bound target directory; found %d" % len(matches))
    return matches[0]


def log_snapshot(directory):
    path = directory / "fresh_state.log"
    info = regular(path)
    with path.open("rb") as stream:
        offset = max(0, info.st_size - 262144)
        stream.seek(offset)
        data = stream.read(262144)
    lines = data.splitlines()
    if offset:
        lines = lines[1:]
    records = []
    for line in lines:
        try:
            doc = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        progress = doc.get("progress")
        if doc.get("kind") == "fresh_state" and isinstance(progress, dict):
            records.append({k: progress.get(k) for k in
                            ("component", "states", "events", "predictions", "max_abs_error")})
    return dict(bytes=info.st_size, mtime_ns=info.st_mtime_ns,
                parsed_progress_records=len(records), last_progress=records[-3:],
                result_present=(directory / "fresh_state" / "result.json").is_file(),
                failure_present=(directory / "fresh_state" / "failure.json").is_file(),
                terminal_present=(directory / "fresh_state" / "terminal.json").is_file())


def process_snapshot(unit, directory):
    expected_db = "/clearml_agent_cache/%s/%s/sequence.sqlite" % (CACHE_NAME, directory.name)
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            with (proc / "cmdline").open("rb") as stream:
                raw = stream.read(32768)
            if b"qualified_query_cache_linux_entry.py" not in raw:
                continue
            args = raw.decode(errors="replace").split("\0")
            if "--database" not in args or "--database-sha256" not in args:
                continue
            if args[args.index("--database") + 1] != expected_db:
                continue
            if args[args.index("--database-sha256") + 1] != EXPECTED[unit]:
                raise ValueError("Process database binding differs")
            fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
            record = dict(pid=int(proc.name), ppid=int(fields[1]), state=fields[0],
                          cpu_seconds=(int(fields[11]) + int(fields[12])) / TICKS,
                          start_ticks=int(fields[19]), threads=int(fields[17]),
                          rss_bytes=int(fields[21]) * os.sysconf("SC_PAGE_SIZE"))
            for name in ("io", "wchan"):
                try:
                    body = (proc / name).read_text()
                    record[name] = ({k: int(v.strip()) for k, v in
                                     (line.split(":", 1) for line in body.splitlines())}
                                    if name == "io" else body.strip())
                except OSError as error:
                    record[name + "_unavailable"] = type(error).__name__
            found.append(record)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            continue
    return found


def count_states(directory, deadline):
    """Read only B-tree row counts, never payloads or numerical histories."""
    path = directory / "sequence.sqlite"
    info = regular(path)
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True, timeout=0)
    counts = []
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA cache_size=-4096")
        db.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        components = [row[0] for row in db.execute("SELECT component FROM component_catalog ORDER BY component")]
        if not components or len(components) > 1000 or any(type(c) is not int or c < 0 for c in components):
            raise ValueError("Unexpected component catalog")
        for component in components:
            if time.monotonic() >= deadline:
                raise TimeoutError("Bounded metadata scan expired")
            count, = db.execute('SELECT COUNT(*) FROM "pc%d_states"' % component).fetchone()
            counts.append([component, count])
        return dict(database_bytes=info.st_size, component_count=len(components),
                    total_states=sum(n for _, n in counts), component_states=counts,
                    metadata_count_complete=True, database_open_mode="ro+immutable")
    finally:
        db.close()


def summarize_counts(counts, sample):
    records = sample["log"]["last_progress"]
    if not records:
        return {}
    latest = records[-1]
    last = latest["component"]
    pairs = counts["component_states"]
    completed = [(c, n) for c, n in pairs if c <= last]
    remaining = [(c, n) for c, n in pairs if c > last]
    return dict(last_logged_completed_component=last,
                completed_component_count=len(completed), total_components=len(pairs),
                logged_states=latest["states"],
                state_count_through_logged_component=sum(n for _, n in completed),
                total_states=counts["total_states"],
                next_component=remaining[0] if remaining else None,
                remaining_states_after_log=sum(n for _, n in remaining),
                largest_remaining_components=sorted(remaining, key=lambda row: row[1], reverse=True)[:6])


def main():
    if not ROOT.is_dir() or ROOT.is_symlink():
        raise RuntimeError("Pinned read-only target cache not visible")
    mount = next((line for line in Path("/proc/self/mountinfo").read_text().splitlines()
                  if line.split()[4] == "/inspection-cache"), None)
    if mount is None or "ro" not in mount.split()[5].split(","):
        raise RuntimeError("Inspection cache must be mounted read-only")
    try:
        os.nice(10)
    except OSError:
        pass
    targets = {}
    for unit in EXPECTED:
        try:
            directory, binding = locate(unit)
            targets[unit] = directory
            emit("binding", unit=unit, directory=directory.name,
                 started_at=binding.get("started_at"), database_sha256=binding["database_sha256"],
                 readonly_mount_verified=True, experiment_recompute=False)
        except Exception as error:
            emit("target_unavailable", unit=unit, error_type=type(error).__name__, detail=str(error))
    if not targets:
        raise RuntimeError("No target bindings could be verified")
    metadata = {}
    previous = {}
    for index in range(4):
        for unit, directory in targets.items():
            try:
                sample = dict(log=log_snapshot(directory), processes=process_snapshot(unit, directory),
                              monotonic_seconds=time.monotonic())
                before = previous.get(unit)
                if before:
                    elapsed = sample["monotonic_seconds"] - before["monotonic_seconds"]
                    pairs = []
                    for process in sample["processes"]:
                        old = next((p for p in before["processes"] if
                                    (p["pid"], p["start_ticks"]) == (process["pid"], process["start_ticks"])), None)
                        if old:
                            delta = process["cpu_seconds"] - old["cpu_seconds"]
                            pairs.append(dict(pid=process["pid"], cpu_seconds_delta=round(delta, 3),
                                              interval_seconds=round(elapsed, 3),
                                              core_utilization=round(delta / elapsed, 4)))
                    sample["interval"] = dict(process_cpu=pairs,
                                              log_bytes_delta=sample["log"]["bytes"]-before["log"]["bytes"])
                if unit in metadata:
                    sample["count_progress"] = summarize_counts(metadata[unit], sample)
                emit("sample", unit=unit, index=index, **sample)
                previous[unit] = sample
            except Exception as error:
                emit("sample_unavailable", unit=unit, index=index,
                     error_type=type(error).__name__, detail=str(error))
        if index == 0:
            deadline = time.monotonic() + 20
            for unit, directory in targets.items():
                try:
                    metadata[unit] = count_states(directory, deadline)
                    emit("metadata", unit=unit, **metadata[unit])
                except Exception as error:
                    emit("metadata_unavailable", unit=unit, error_type=type(error).__name__, detail=str(error))
        if index < 3:
            time.sleep(30)
    emit("finished", inspected_units=sorted(targets), experiment_recompute=False,
         target_files_modified=False, target_processes_signaled=False)


if __name__ == "__main__":
    main()
