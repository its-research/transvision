"""Full-grain synthetic storage controls, with independently corrupted inputs."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
from collect_sequences import validate_index, verify_archive, sha

ROOT = Path(__file__).resolve().parent
plan = json.loads((ROOT / "plan-candidate.json").read_text())
task_id = "synthetic-transport-task"
ids = [f"{i:04}" for i in range(46)]
counts = {s: (160 if i < 45 else 245) for i, s in enumerate(ids)}
events = {"origin_us_by_sequence": dict.fromkeys(ids, 0),
          "events": [{"sequence_id": s} for s in ids for _ in range(counts[s])]}
receipt = {"task_id": task_id, "failure": None, "all_46_sequences_7445_events_completed": True,
           "output_layout": plan["output_storage_layout"], "plan": dict(plan, storage_task_id=task_id),
           "sequence_storage": [], "ranks": []}
artifacts, records, readbacks = {}, {}, {}
checks = {}
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for rank in range(4):
        assigned = ids[rank::4]
        receipt["ranks"].append({
            "rank": rank, "seed": 3407, "world_size": 4, "all_sequences_completed": True,
            "events_committed": sum(counts[s] for s in assigned),
            "sequences": [{"sequence_id": s, "completed": True, "failure": None,
                           "expected_events": counts[s], "committed_events": counts[s],
                           "factor_parity": {"full_original_factor_row_numeric_parity": True,
                                            "atol": 1e-4, "rtol": 1e-4}} for s in assigned]})
        for s in assigned:
            key = f"replay-rank{rank}-sequence{s}"
            member_root = f"rank-{rank}/{s}"
            members = []
            with tarfile.open(root / key, "w:gz") as archive:
                for name in ("state.sqlite", "audit.jsonl", "predictions.jsonl",
                             "receipt.json", "plan.json", "resources.json", "timings.json"):
                    data = (key + ":" + name).encode()
                    info = tarfile.TarInfo(member_root + "/" + name)
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
                    members.append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            record = {
                "task_id": task_id, "rank": rank, "sequence_id": s, "artifact": key,
                "archive_member_root": member_root, "archive_sha256": sha(root / key),
                "archive_bytes": (root / key).stat().st_size, "members": members,
                "remote_full_byte_readback": True, "scientific_acceptance": False,
            }
            receipt["sequence_storage"].append(record)
            records[key] = record
            artifacts[key] = {"hash": record["archive_sha256"], "content_size": record["archive_bytes"]}
            readbacks[key] = {"task_id": task_id, "artifact": key, "sha256": record["archive_sha256"],
                              "bytes": record["archive_bytes"], "full_remote_byte_readback": True}
    indexes = validate_index(receipt, plan, task_id, events, artifacts, records, readbacks)
    assert len(indexes) == 46
    for record in indexes:
        verify_archive(root / record["artifact"], record)
    checks["all_46_sequences_7445_events_and_322_members"] = True
    mutations = {
        "missing_sequence": lambda r: r["sequence_storage"].pop(),
        "duplicate_sequence": lambda r: r["sequence_storage"].__setitem__(1, r["sequence_storage"][0]),
        "wrong_task_binding": lambda r: r["sequence_storage"][0].__setitem__("task_id", "other"),
        "wrong_rank": lambda r: r["sequence_storage"][0].__setitem__("rank", 3),
        "wrong_seed": lambda r: r["ranks"][0].__setitem__("seed", 2027),
        "wrong_event_count": lambda r: r["ranks"][0]["sequences"][0].__setitem__("committed_events", 159),
        "relaxed_tolerance": lambda r: r["ranks"][0]["sequences"][0]["factor_parity"].__setitem__("atol", 1e-3),
        "incomplete_status": lambda r: r.__setitem__("all_46_sequences_7445_events_completed", False),
    }
    for label, mutate in mutations.items():
        altered = copy.deepcopy(receipt)
        mutate(altered)
        try:
            validate_index(altered, plan, task_id, events, artifacts, records, readbacks)
        except AssertionError:
            checks[label] = True
        else:
            raise AssertionError(label)
    first = indexes[0]
    with tarfile.open(root / first["artifact"], "r:gz") as archive:
        original_members = [(m["path"], archive.extractfile(first["archive_member_root"] + "/" + m["path"]).read())
                            for m in first["members"]]
    altered_members = list(original_members)
    name, data = altered_members[0]
    altered_members[0] = (name, b"!" + data[1:])
    # Re-register a corrupt archive's outer hash; member checks must still fail.
    for label, names in (
            ("wrong_member_sha", altered_members),
            ("path_traversal", [("../outside", b"x")]),
            ("duplicate_tar_member", original_members + [original_members[0]])):
        target = root / label
        with tarfile.open(target, "w:gz") as archive:
            for name, data in names:
                info = tarfile.TarInfo(first["archive_member_root"] + "/" + name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        altered = copy.deepcopy(first)
        altered.update(archive_sha256=sha(target), archive_bytes=target.stat().st_size)
        try:
            verify_archive(target, altered)
        except AssertionError:
            checks[label] = True
        else:
            raise AssertionError(label)
report = {"passed": True, "cases": checks, "synthetic_transport_only": True,
          "collector_sha256": sha(ROOT / "collect_sequences.py"), "scientific_acceptance": False}
(ROOT / "collection-check.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
