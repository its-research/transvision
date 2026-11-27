"""Bind retained A100 native files to final archive bytes before each oracle run."""
import hashlib
import json
from pathlib import Path
import stat

TASK = "ee2b5167a542488e91292b7c68c47b8c"
MEMBERS = {"audit.jsonl", "plan.json", "predictions.jsonl", "receipt.json",
           "resources.json", "sequence-0.sqlite", "timings.json"}


def load_coverage(readback, sequence_ranks, expected_summary_sha, expected_rank_shas):
    readback = Path(readback)
    raw = (readback / "summary.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected_summary_sha
    summary = json.loads(raw)
    assert summary["task_id"] == TASK and summary["complete_byte_readback"] is True
    assert summary["sequences"] == 46 and summary["events"] == 7445 and summary["members"] == 322
    assert len(sequence_ranks) == 46 and set(sequence_ranks.values()) == set(range(4))
    assert set(expected_rank_shas) == set(range(4))
    covered = {}
    for rank in range(4):
        raw = (readback / f"replay-rank{rank}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected_rank_shas[rank]
        rows = json.loads(raw)
        assert rows.keys() == {seq for seq, owner in sequence_ranks.items() if owner == rank}
        for sequence, files in rows.items():
            assert set(files) == MEMBERS and sequence not in covered
            covered[sequence] = files
    assert covered.keys() == sequence_ranks.keys()
    return covered


def verify_native(production_root, rank, sequence, expected):
    assert rank in range(4) and len(sequence) == 4 and sequence.isascii() and sequence.isdigit()
    assert set(expected) == MEMBERS
    base = Path(production_root)
    rank_path = base / f"rank-{rank}"
    native = rank_path / sequence
    assert base.name == f"rbf-teacher2027-production-{TASK}"
    assert all(path.is_dir() and not path.is_symlink() for path in (base, rank_path, native))
    assert {item.name for item in native.iterdir()} == MEMBERS
    for name, record in sorted(expected.items()):
        path = native / name
        before = path.lstat()
        assert stat.S_ISREG(before.st_mode) and before.st_size == record["bytes"]
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        after = path.lstat()
        assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
        assert digest == record["sha256"], f"{sequence}/{name}: archive SHA mismatch"
    return native
