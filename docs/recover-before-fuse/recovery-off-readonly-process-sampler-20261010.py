"""Run on the Linux host with explicitly identified replay PIDs.

Print two read-only snapshots 30 seconds apart. No signals, ptrace,
environment reads, database opens, or experiment mutations.
"""
import argparse
import json
import time
from pathlib import Path


def read(path):
    try:
        return path.read_text()
    except (OSError, UnicodeError) as exc:
        return {"unavailable": type(exc).__name__}


def snapshot(pids):
    rows = []
    for pid in pids:
        proc = Path('/proc') / str(pid)
        row = {"pid": pid, "exists": proc.exists()}
        for name in ('stat', 'status', 'io', 'wchan', 'stack'):
            row[name] = read(proc / name)
        base = proc / 'root/root/.clearml/venvs-builds/code/rbf-original-joint-exclusive-replay'
        row['files'] = []
        for pattern in ('rank-*-receipt.json', 'rank-*/0002/*.sqlite*',
                        'rank-*/0002/predictions.jsonl', 'rank-*/0002/audit.jsonl'):
            try:
                for path in base.glob(pattern):
                    info = path.stat()
                    row['files'].append({"path": str(path.relative_to(base)),
                                         "bytes": info.st_size, "mtime_ns": info.st_mtime_ns})
            except OSError as exc:
                row['files'].append({"unavailable": type(exc).__name__})
        rows.append(row)
    return {"sample_time_unix": time.time(), "processes": rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pids', type=int, nargs='+')
    args = parser.parse_args()
    if any(pid <= 0 for pid in args.pids):
        parser.error('PIDs must be positive and verified to belong to the task')
    print(json.dumps(snapshot(args.pids)), flush=True)
    time.sleep(30)
    print(json.dumps(snapshot(args.pids)), flush=True)
