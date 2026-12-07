"""Collect all 46 terminal teacher sequences to the external evidence disk.

Full registered archive SHA and every member byte are checked. This establishes
transport/coverage only; independent target and trajectory verification follows.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def relative_name(name):
    assert isinstance(name, str) and name and "\\" not in name
    path = PurePosixPath(name)
    assert not path.is_absolute() and all(v not in ("", ".", "..") for v in name.split("/"))
    return path


def validate_index(receipt, plan, task_id, events, artifacts, storage_records, readbacks):
    assert receipt["task_id"] == task_id and receipt["failure"] is None
    assert receipt["all_46_sequences_7445_events_completed"] is True
    assert receipt["output_layout"] == plan["output_storage_layout"] == "per_sequence_remote_verified_v1"
    for key, value in plan.items():
        assert receipt["plan"][key] == value, ("changed plan", key)
    assert set(receipt["plan"]) - set(plan) <= {"storage_task_id", "cache_relative_root"}
    assert receipt["plan"]["storage_task_id"] == task_id
    expected = Counter(e["sequence_id"] for e in events["events"])
    assert len(expected) == 46 and sum(expected.values()) == 7445
    assert set(expected) == set(events["origin_us_by_sequence"])
    sequences = sorted(expected)
    assert {r["rank"] for r in receipt["ranks"]} == set(range(4))
    assert len(receipt["ranks"]) == 4
    completed = {}
    for rank in receipt["ranks"]:
        i = rank["rank"]
        assert rank["all_sequences_completed"] is True and rank["seed"] == plan["seed"]
        assert rank["world_size"] == 4
        assert [s["sequence_id"] for s in rank["sequences"]] == sequences[i::4]
        assert rank["events_committed"] == sum(expected[s] for s in sequences[i::4])
        for sequence in rank["sequences"]:
            s = sequence["sequence_id"]
            assert s not in completed and sequence["completed"] is True and sequence["failure"] is None
            assert sequence["expected_events"] == sequence["committed_events"] == expected[s]
            parity = sequence["factor_parity"]
            assert parity["full_original_factor_row_numeric_parity"] is True
            assert parity["atol"] == parity["rtol"] == 1e-4
            completed[s] = i
    indexes = receipt["sequence_storage"]
    assert len(indexes) == 46 and len(storage_records) == len(readbacks) == 46
    seen = set()
    for record in indexes:
        s = record["sequence_id"]
        assert s in completed and s not in seen
        seen.add(s)
        assert record["task_id"] == task_id and record["rank"] == completed[s]
        key = f"replay-rank{completed[s]}-sequence{s}"
        assert record["artifact"] == key and record["archive_member_root"] == f"rank-{completed[s]}/{s}"
        assert record["remote_full_byte_readback"] is True and record["scientific_acceptance"] is False
        assert record == storage_records[key], "receipt and registered sequence index differ"
        artifact = artifacts[key]
        assert valid_digest(record["archive_sha256"]) and type(record["archive_bytes"]) is int
        assert record["archive_sha256"] == artifact["hash"] and record["archive_bytes"] == artifact["content_size"]
        proof = readbacks[key]
        assert proof["task_id"] == task_id and proof["artifact"] == key
        assert proof["full_remote_byte_readback"] is True
        assert proof["sha256"] == record["archive_sha256"] and proof["bytes"] == record["archive_bytes"]
        members = record["members"]
        names = [str(relative_name(m["path"])) for m in members]
        assert len(names) == len(set(names))
        assert sum(n.endswith(".sqlite") for n in names) == 1
        assert {"audit.jsonl", "predictions.jsonl", "receipt.json", "plan.json", "resources.json", "timings.json"} <= set(names)
        assert not any(n.endswith(("-journal", "-wal", "-shm")) for n in names)
        for member in members:
            assert type(member["bytes"]) is int and member["bytes"] >= 0 and valid_digest(member["sha256"])
    assert seen == set(expected)
    return indexes


def verify_archive(path, record):
    assert Path(path).stat().st_size == record["archive_bytes"]
    assert sha(path) == record["archive_sha256"]
    root = record["archive_member_root"]
    relative_name(root)
    expected = {root + "/" + m["path"]: m for m in record["members"]}
    seen = set()
    files = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = member.name
            relative_name(name)
            assert name not in seen and (name == root or name.startswith(root + "/"))
            seen.add(name)
            assert member.isfile() or member.isdir()
            if member.isdir():
                continue
            assert name in expected and member.size == expected[name]["bytes"]
            digest = hashlib.sha256()
            total = 0
            stream = archive.extractfile(member)
            for block in iter(lambda: stream.read(1024**2), b""):
                total += len(block)
                assert total <= member.size
                digest.update(block)
            assert total == member.size and digest.hexdigest() == expected[name]["sha256"]
            files.add(name)
    assert files == set(expected)
    return {"artifact": record["artifact"], "members": len(files),
            "archive_sha256": record["archive_sha256"], "all_member_bytes_verified": True}


def storage_inventory(indexes):
    """Payload sizes only; independent-reader scratch and RAM remain separate."""
    sequences = [dict(sequence_id=r["sequence_id"],
                      archive_bytes=r["archive_bytes"],
                      unpacked_bytes=sum(m["bytes"] for m in r["members"]))
                 for r in indexes]
    return dict(sequences=sequences,
                retained_archive_bytes=sum(r["archive_bytes"] for r in sequences),
                largest_single_sequence_payload_bytes=max(
                    r["archive_bytes"] + r["unpacked_bytes"] for r in sequences),
                execution_storage_admitted=False,
                excludes=["reader scratch and outputs", "runtime and model inputs",
                          "transport staging copies", "filesystem overhead"])


def registry(task):
    assert str(task.status) == "completed"
    rows = {}
    for artifact in task.data.execution.artifacts:
        row = artifact.to_dict()
        key = row["key"]
        assert Path(key).name == key and key not in rows and not key.endswith(".partial")
        assert key not in {"collection.json", "events.json", "manifest.json"}
        assert valid_digest(row["hash"]) and type(row["content_size"]) is int and row["content_size"] >= 0
        rows[key] = {k: row[k] for k in ("uri", "hash", "content_size")}
    return rows


def download(http, row, target):
    url = urlsplit(row["uri"])
    assert url.scheme == "http" and url.netloc in ("10.100.34.118:8081", "10.100.35.118:8081")
    assert not target.exists()
    partial = target.with_name(target.name + ".partial")
    digest = hashlib.sha256()
    total = 0
    with http.get(row["uri"], headers={"Accept-Encoding": "identity"},
                  stream=True, timeout=(15, 120), allow_redirects=False) as response:
        response.raise_for_status()
        assert response.status_code == 200
        # Hash the registered representation, never requests' decoded substitute.
        assert response.headers.get("Content-Encoding", "identity").lower() == "identity"
        with partial.open("xb") as stream:
            for block in response.iter_content(1024**2):
                total += len(block)
                assert total <= row["content_size"]
                stream.write(block)
                digest.update(block)
    assert total == row["content_size"] and digest.hexdigest() == row["hash"]
    partial.rename(target)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    assert output.is_relative_to(Path("/Volumes/Data/test/recover-before-fuse"))
    assert not any(p.is_symlink() for p in (output, *output.parents))
    submission = json.loads((ROOT / "submission.json").read_text())
    task_id, plan = submission["task_id"], submission["plan"]
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task = Task.get_task(task_id=task_id)
    artifacts = registry(task)
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == plan["bootstrap_sha256"]
    output.mkdir(exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    with requests.Session() as http:
        http.headers.update(Session().add_auth_headers({}))
        download(http, artifacts["receipt"], output / "receipt")
        receipt = json.loads((output / "receipt").read_text())
        download(http, artifacts["exclusive-source-manifest"], output / "exclusive-source-manifest")
        source = json.loads((output / "exclusive-source-manifest").read_text())
        assert source["bootstrap_sha256"] == plan["bootstrap_sha256"]
        assert source["patches"] == plan["exclusive_patches"]
        assert source["source_replacements"] == plan["source_replacements"]
        assert source["configuration"] == plan["configuration"]
        assert source["original_source"] == plan["source"]
        spec = plan["events"]
        parent = Task.get_task(task_id=spec["task"])
        assert str(parent.status) == "completed"
        artifact = parent.artifacts[spec["key"]]
        assert artifact.hash == spec["sha256"] and artifact.size == spec["bytes"]
        download(http, {"uri": artifact.url, "hash": artifact.hash, "content_size": artifact.size}, output / "events.json")
        events = json.loads((output / "events.json").read_text())
        records, readbacks = {}, {}
        assert len(receipt["sequence_storage"]) == 46
        for record in receipt["sequence_storage"]:
            key = record["artifact"]
            assert re.fullmatch(r"replay-rank[0-3]-sequence[0-9]+", key) and key not in records
            for suffix, target in (("-storage", records), ("-byte-readback", readbacks)):
                name = key + suffix
                download(http, artifacts[name], output / name)
                target[key] = json.loads((output / name).read_text())
        indexes = validate_index(receipt, plan, task_id, events, artifacts, records, readbacks)
        (output / "sequence-storage-inventory.json").write_text(
            json.dumps(storage_inventory(indexes), indent=2) + "\n")
        needed = sum(r["archive_bytes"] for r in indexes)
        assert shutil.disk_usage(output).free > needed
        result = {"task_id": task_id, "sequences": [], "full_transport_readback": False,
                  "scientific_acceptance": False}
        for record in indexes:
            path = output / record["artifact"]
            download(http, artifacts[record["artifact"]], path)
            result["sequences"].append(verify_archive(path, record))
            (output / "collection.json").write_text(json.dumps(result, indent=2) + "\n")
    task.reload()
    assert registry(task) == artifacts
    result["full_transport_readback"] = True
    (output / "collection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"task_id": task_id, "sequences": 46, "full_transport_readback": True,
                      "scientific_acceptance": False}))


if __name__ == "__main__":
    main()
