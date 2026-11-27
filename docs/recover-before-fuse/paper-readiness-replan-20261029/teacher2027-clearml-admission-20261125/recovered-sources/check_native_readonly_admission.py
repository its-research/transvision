"""Verify the exact production inventory through a read-only XFS view."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

TASK = "ee2b5167a542488e91292b7c68c47b8c"
NAMES = {"audit.jsonl", "plan.json", "predictions.jsonl", "receipt.json",
         "resources.json", "sequence-0.sqlite", "timings.json"}
ASSEMBLY = 651450939073
PACKAGE = 3053823815


def mount_view(path):
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        assert len(fields) >= 6
        point = Path(fields[4])
        if path.is_relative_to(point):
            matches.append((len(point.parts), point, fields[5].split(","), right.split()[0]))
    depth = max(row[0] for row in matches)
    return next(row[1:] for row in reversed(matches) if row[0] == depth)


def check_members(source, inventory, canonical_source):
    total = 0
    for rank_name, sequences in inventory.items():
        assert rank_name in {"rank-0", "rank-1", "rank-2", "rank-3"}
        for sid, files in sequences.items():
            assert len(sid) == 4 and sid.isascii() and sid.isdigit() and set(files) == NAMES
            directory = source / rank_name / sid
            assert directory.resolve(strict=True) == directory and set(os.listdir(directory)) == NAMES
            for name, expected_size in files.items():
                fd = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    opened = os.fstat(fd)
                    original = (canonical_source / rank_name / sid / name).lstat()
                    assert stat.S_ISREG(opened.st_mode) and opened.st_size == expected_size
                    assert (opened.st_dev, opened.st_ino) == (original.st_dev, original.st_ino)
                finally:
                    os.close(fd)
                total += 1
    return total


def check(source, cache, inventory, reserve, expanded):
    assert source == source.resolve(strict=True) and cache == cache.resolve(strict=True)
    canonical_source = cache / f"rbf-teacher2027-production-{TASK}"
    assert canonical_source.resolve(strict=True) == canonical_source
    source_mount, source_flags, source_fs = mount_view(source)
    _, cache_flags, cache_fs = mount_view(cache)
    assert source_mount == source and "ro" in source_flags and source_fs == "xfs"
    assert "rw" in cache_flags and cache_fs == "xfs"
    assert not cache.is_relative_to(source) and os.path.samefile(source, canonical_source)
    assert not os.access(source, os.W_OK) and os.access(cache, os.W_OK | os.X_OK)
    assert set(inventory) == {f"rank-{rank}" for rank in range(4)}
    sequences = [sid for files in inventory.values() for sid in files]
    assert len(sequences) == len(set(sequences)) == 46
    assert check_members(source, inventory, canonical_source) == 322
    disk = os.statvfs(cache)
    free = disk.f_frsize * disk.f_bavail
    required = ASSEMBLY + PACKAGE + expanded + reserve
    assert reserve > 0 and expanded > 0 and free >= required, (free, required)
    return dict(source_task=TASK, source_members_opened_readonly=322, source_payload_hashed=False,
                source_readonly_mount=str(source_mount), filesystem=cache_fs,
                available_bytes=free, required_bytes=required, storage_reserve_bytes=reserve,
                acceptance_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "cache", "inventory"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--reserve-bytes", required=True, type=int)
    args = parser.parse_args()
    raw = args.inventory.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == args.inventory_sha256
    spec = json.loads(raw)
    assert spec["task_id"] == TASK
    report = check(args.source.absolute(), args.cache.absolute(), spec["ranks"],
                   args.reserve_bytes, spec["expanded_input_bytes"])
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    assert not __import__("sys").flags.optimize
    main()
