"""Full archive/member byte inspection and exact CPU scratch sizing.

Reads collected archives on external storage without extracting databases or
executing numerical checks. No resource admission or scientific acceptance.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from bind_semantic_database import digest

HERE = Path(__file__).resolve().parent
TASK_ID = "03225babc6c34e45b56f202190ddfcb0"


def safe_name(name):
    assert isinstance(name, str) and name and "\\" not in name
    path = PurePosixPath(name)
    assert not path.is_absolute() and all(p not in ("", ".", "..") for p in name.split("/"))
    return path


def inspect_archive(path, registered, rank, assigned):
    path = Path(path).absolute()
    assert not any(p.is_symlink() for p in (path, *path.parents))
    assert path.stat().st_size == registered["content_size"] and digest(path) == registered["hash"]
    expected_root = f"rank-{rank}"
    members, seen = [], set()
    per_sequence = {s:0 for s in assigned}
    databases = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = str(safe_name(member.name))
            assert name not in seen and (name == expected_root or name.startswith(expected_root + "/"))
            seen.add(name)
            assert member.isfile() or member.isdir()
            if member.isdir():
                continue
            parts = PurePosixPath(name).parts
            assert len(parts) >= 3 and parts[1] in assigned
            sequence = parts[1]
            checksum, size = hashlib.sha256(), 0
            with archive.extractfile(member) as stream:
                for data in iter(lambda: stream.read(1024**2), b""):
                    size += len(data)
                    assert size <= member.size
                    checksum.update(data)
            assert size == member.size
            row = dict(path=name,bytes=size,sha256=checksum.hexdigest(),sequence_id=sequence)
            members.append(row)
            per_sequence[sequence] += size
            assert not name.endswith(("-journal", "-wal", "-shm"))
            if name.endswith(".sqlite"):
                assert sequence not in databases
                databases[sequence] = row
    assert set(databases) == set(assigned)
    for sequence in assigned:
        names = {str(PurePosixPath(r["path"]).relative_to(expected_root + "/" + sequence))
                 for r in members if r["sequence_id"] == sequence}
        assert {"audit.jsonl","predictions.jsonl","receipt.json","plan.json","resources.json","timings.json"} <= names
    assert digest(path) == registered["hash"]
    return dict(rank=rank,archive_sha256=registered["hash"],archive_bytes=registered["content_size"],
                members=members,databases=databases,per_sequence_uncompressed_bytes=per_sequence,
                total_uncompressed_file_bytes=sum(r["bytes"] for r in members),
                all_member_bytes_verified=True)


def inspect(root):
    root = Path(root).absolute()
    assert root.is_relative_to(Path("/Volumes/Data/test/recover-before-fuse"))
    assert not any(p.is_symlink() for p in (root, *root.parents))
    submission = json.loads((HERE / "full-submission.json").read_text())
    plan = submission["plan"]
    assert submission["task_id"] == TASK_ID
    manifest_path, download_path = root/"manifest.json", root/"download-receipt.json"
    manifest = json.loads(manifest_path.read_text())
    download = json.loads(download_path.read_text())
    assert download["task_id"] == TASK_ID and download["full_byte_readback_complete"] is True
    receipt = json.loads((root/"receipt").read_text())
    assert digest(root/"receipt") == manifest["receipt"]["hash"]
    assert receipt["task_id"] == TASK_ID and receipt["failure"] is None
    assert receipt["all_46_sequences_7445_events_completed"] is True
    for key,value in plan.items():
        assert receipt["plan"][key] == value
    assert digest(root/"events.json") == plan["events"]["sha256"]
    events = json.loads((root/"events.json").read_text())
    sequences = sorted(events["origin_us_by_sequence"])
    assert len(sequences) == 46 and len(events["events"]) == 7445
    initial = {str(p):digest(p) for p in (manifest_path,download_path,root/"receipt",root/"events.json")}
    reports = [inspect_archive(root/f"replay-rank{rank}",manifest[f"replay-rank{rank}"],rank,sequences[rank::4])
               for rank in range(4)]
    assert len({s for rank in reports for s in rank["databases"]}) == 46
    assert all(digest(Path(p)) == value for p,value in initial.items())
    archive_bytes = sum(r["archive_bytes"] for r in reports)
    largest_rank = max(r["total_uncompressed_file_bytes"] for r in reports)
    largest_sequence = max(v for r in reports for v in r["per_sequence_uncompressed_bytes"].values())
    largest_database = max(db["bytes"] for r in reports for db in r["databases"].values())
    return dict(task_id=TASK_ID,checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                input_snapshots=initial,ranks=reports,registered_archive_bytes=archive_bytes,
                largest_rank_uncompressed_bytes=largest_rank,
                largest_sequence_uncompressed_bytes=largest_sequence,
                largest_database_bytes=largest_database,
                existing_rank_driver_data_peak_bytes=archive_bytes+largest_rank,
                alternative_streaming_database_scratch_bytes=largest_database,
                sizing_excludes_qualified_inputs_runtime_other_live_tasks_and_reserves=True,
                actual_CPU_admission_passed=False,alternative_streaming_driver_qualified=False,
                semantic_or_factor_acceptance=False,scientific_acceptance=False,
                inspector_sha256=digest(Path(__file__)))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("readback",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    result=inspect(args.readback)
    with args.output.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("ranks","input_snapshots")}))
