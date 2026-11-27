"""Join external per-sequence acknowledgements and run the original final checker."""
if not __debug__:
    raise RuntimeError("Python assertions are required for this verifier")

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HANDOFF_SHA = "1b6ac357ab07098b16441b0e7440e5d1abc0d6426717a2f340a05a518a68b636"
CHECKER_SHA = "61f5cd19f71a225c6c8e54ca51874f41b3354d1fc1c07285d8a25f237045c047"
STORAGE_SHA = "80a0db4605a19d5a2684b5c6569972097834e4f7073dc8debd06568f0e7a272d"
RECIPE = "c0fa98c8f4ddeaf9581cbc5404ad6422335136331999ee0e856b3ec8621e77d9"


def read(path, expected_sha=None):
    assert path.is_file() and path.resolve(strict=True) == path and path.stat().st_size < 64 * 1024**2
    raw = path.read_bytes()
    if expected_sha:
        assert hashlib.sha256(raw).hexdigest() == expected_sha
    return raw


def write(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)


def unique_rows(rows, scope):
    assert isinstance(rows, list) and len(rows) == len(scope) == 46
    assert {row["sequence_id"] for row in rows} == scope
    assert len({row["reader_task_id"] for row in rows}) == 46
    assert not {row["producer_task_id"] for row in rows} & {row["reader_task_id"] for row in rows}
    return sorted(rows, key=lambda x: x["sequence_id"])


def read_ack_member(ack, root, member):
    matches = [row for row in ack["members"] if row["path"] == member]
    assert len(matches) == 1
    val = matches[0]
    raw = read(root / member, val["sha256"])
    assert len(raw) == val["bytes"]
    return raw


def join(args, *, fetch_registered=None):
    from clearml import Task
    import importlib.util

    own_id = os.environ["CLEARML_TASK_ID"]
    assert sys.platform == "linux" and __debug__ and Task.current_task().id == own_id
    storage_path = args.code / "prepared/low_disk_storage.py"
    read(storage_path, STORAGE_SHA)
    spec = importlib.util.spec_from_file_location("pinned_storage", storage_path)
    storage = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = storage
    spec.loader.exec_module(storage)
    checker = args.code / "recovered-sources/verify_completed_acceptance.py"
    read(checker, CHECKER_SHA)
    handoff = json.loads(read(args.evidence / "final-oracle-handoff.json", HANDOFF_SHA))
    source = handoff["task_id"]
    pins = handoff["readback_files_sha256"]
    report_root = args.evidence / "readback"
    for name, expected in pins.items():
        read(report_root / name, expected)
    native = {}
    for i in range(4):
        rank = json.loads(read(report_root / f"replay-rank{i}.json"))
        assert native.keys().isdisjoint(rank)
        native.update(rank)
    scope = set(native)
    prereq = json.loads(read(args.evidence / "prerequisite.json", args.prerequisite_sha))
    assert prereq["original_teacher_admission_passed"] is True
    rows = unique_rows(json.loads(read(args.mapping, args.mapping_sha)), scope)
    assert not args.output.exists()
    args.output.mkdir()
    totals, labels, evidence = [], 0, []
    for row in rows:
        sid = row["sequence_id"]
        assert re.fullmatch("[0-9]{4}", sid)
        work = args.receipts / sid
        ack_path = work / "ack.json"
        if fetch_registered:
            work.mkdir()
            reader = Task.get_task(task_id=row["reader_task_id"])
            assert str(reader.status) == "completed" and reader.id != own_id
            assert hashlib.sha256(reader.data.script.diff.encode()).hexdigest() == row["reader_entry_sha256"]
            fetch_registered(reader, row["ack_key"], row["ack_sha256"], ack_path)
        ack = json.loads(read(ack_path, row["ack_sha256"]))
        assert ack["schema"] == "teacher2027-evidence-readback-ack-v1" and ack["sequence_id"] == sid
        assert type(ack["reader_exit_code"]) is int and ack["reader_exit_code"] == 0
        assert all(ack[key] is True for key in ("complete_eof", "registered_sha256_verified",
                                                "all_members_sha256_verified", "sequence_validation_passed"))
        assert own_id not in (row["reader_task_id"], row["producer_task_id"])
        producer = Task.get_task(task_id=row["producer_task_id"])
        assert str(producer.status) == "completed"
        assert hashlib.sha256(producer.data.script.diff.encode()).hexdigest() == row["producer_entry_sha256"]
        authority = storage.verify_clearml_ack_authority(
            ack_path=ack_path, expected_reader_task_id=row["reader_task_id"],
            expected_reader_entry_sha256=row["reader_entry_sha256"], ack_artifact_key=row["ack_key"],
            expected_producer_task_id=row["producer_task_id"])
        assert authority.ack_sha256 == row["ack_sha256"]
        members = work / "members"
        if fetch_registered:
            (members / sid).mkdir(parents=True)
            for key, name in (("independent", sid + "-independent.json"), ("child-exit", sid + "/child-exit.json")):
                matches = [member for member in ack["members"] if member["path"] == name]
                assert len(matches) == 1
                fetch_registered(reader, key, matches[0]["sha256"], members / name)
        exit_record = json.loads(read_ack_member(ack, members, sid + "/child-exit.json"))
        assert exit_record["task_id"] == producer.id and exit_record["sequence_id"] == sid
        assert type(exit_record["returncode"]) is int and exit_record["returncode"] == 0
        assert exit_record["process_group_empty"] is exit_record["open_payload_descriptors_absent"] is True
        report_name = sid + "-independent.json"
        raw = read_ack_member(ack, members, report_name)
        report = json.loads(raw)
        assert report["sequence_id"] == sid
        assert report["native_database_sha256"] == native[sid]["sequence-0.sqlite"]["sha256"]
        report_sha = hashlib.sha256(raw).hexdigest()
        write(args.output / report_name, raw)
        totals.append({"sequence_id": sid, "sha256": report_sha, "events": report["independent_report"]["targets"]["events"],
                       "factors": report["factor_report"]["rows"]})
        labels += report["independent_report"]["targets"]["labels"]
        evidence.append({"sequence_id": sid, "ack_sha256": authority.ack_sha256, "reader_task_id": row["reader_task_id"],
                         "producer_task_id": producer.id, "numeric_report_sha256": report_sha})
    summary = {"production_task": source, "production_recipe_sha256": RECIPE,
               "readback_summary_sha256": pins["summary.json"],
               "readback_rank_sha256": [pins[f"replay-rank{i}.json"] for i in range(4)],
               "producer_receipt_sha256": pins["receipt.json"], "source_manifest_sha256": pins["exclusive-source-manifest.json"],
               "events": sum(r["events"] for r in totals), "factor_rows": sum(r["factors"] for r in totals),
               "labels": labels, "sequence_reports": totals, "all_sequence_oracles_passed": True}
    assert summary["events"] == 7445 and summary["factor_rows"] == 225177 and labels > 0
    write(args.output / "summary.json", json.dumps(summary, indent=2, allow_nan=False).encode())
    cmd = [sys.executable, "-IB", str(checker), "--output", str(args.output), "--handoff", str(report_root),
           "--plan", str(args.inputs / "production-plan.json"), "--prerequisite", str(args.evidence / "prerequisite.json"),
           "--inputs", str(args.inputs), "--handoff-sha256", HANDOFF_SHA]
    with (args.output / "final-checker.stdout").open("xb") as stdout, (args.output / "final-checker.stderr").open("xb") as stderr:
        result = subprocess.run(cmd, stdout=stdout, stderr=stderr, check=False)
    write(args.output / "final-checker-exit.json", json.dumps({"returncode": result.returncode}).encode())
    result.check_returncode()
    check = json.loads(read(args.output / "final-checker.stdout"))
    assert check["sequence_reports"] == 46 and check["prerequisite_evidence_sha256"] == args.prerequisite_sha
    assert check["summary_sha256"] == hashlib.sha256(read(args.output / "summary.json")).hexdigest()
    write(args.output / "final-verification.json", json.dumps({"checker": check, "receipts": evidence,
          "checker_sha256": CHECKER_SHA, "actual_checker_exit": result.returncode, "qualified_index_updated": False},
          indent=2, allow_nan=False).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("code", "inputs", "evidence", "receipts", "mapping", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mapping-sha", required=True)
    parser.add_argument("--prerequisite-sha", required=True)
    join(parser.parse_args())
