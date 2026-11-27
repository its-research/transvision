"""Read back the 37-event physical-accounting continuation and verify its SQLite result."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

from clearml import Task
from clearml.backend_api.session import Session
import requests

ROOT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110/physical-accounting-resume273-20261113")
FAILURE = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
TASK = "8a055f373d8e4e5086059269b7d29275"
CONTRACT = "a83d82a28a2eddf38c3a0a4533ccf79db99222f58789826228be74a86943bd3f"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    assert digest(ROOT / "single-event-contract.json") == CONTRACT
    task = Task.get_task(task_id=TASK)
    task.reload()
    status = str(task.status)
    if status not in ("completed", "failed", "stopped"):
        print(json.dumps(dict(task=task.id, status=status, collection_started=False)))
        return
    assert task.data.script.diff == (ROOT / "single-event-remote-loader.py").read_text()
    artifact = task.artifacts["single-transaction-diagnostic"]
    assert artifact.url.startswith("http://10.100.34.118:8081/") and 0 < artifact.size < 4 * 1024**3
    assert shutil.disk_usage(FAILURE).free > artifact.size + 1024**3
    out = FAILURE / "physical-resume273-registered-readback"
    out.mkdir()
    archive = out / "registered-diagnostic.tar.gz"
    with requests.get(artifact.url, headers=Session().add_auth_headers({"Accept-Encoding": "identity"}),
                      stream=True, allow_redirects=False, timeout=(15, 120)) as response, archive.open("xb") as output:
        response.raise_for_status()
        count = 0
        for block in response.iter_content(1024**2):
            count += len(block)
            assert count <= artifact.size
            output.write(block)
    assert count == artifact.size and digest(archive) == artifact.hash

    unpacked = out / "unpacked"
    unpacked.mkdir()
    files = {}
    total = 0
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        size = sum(member.size for member in members)
        assert size < 5 * 1024**3
        assert shutil.disk_usage(FAILURE).free > size + 1024**3
        for member in members:
            relative = PurePosixPath(member.name)
            assert member.isfile() and relative.parts and not relative.is_absolute() and ".." not in relative.parts
            assert member.name == relative.as_posix() and member.name not in files
            total += member.size
            assert total < 5 * 1024**3
            target = unpacked.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, 1024**2)
            assert target.stat().st_size == member.size
            files[member.name] = dict(bytes=member.size, sha256=digest(target))
    layout = json.loads((unpacked / "artifact-layout.json").read_bytes())
    assert {key: value for key, value in files.items() if key != "artifact-layout.json"} == layout["archived"]
    result = dict(task_id=TASK, platform_status=status, archive_bytes=count, archive_sha256=artifact.hash,
                  archived_files_verified=len(files), independent_readback_passed=False)
    receipt = unpacked / "output/terminal.json"
    if receipt.exists():
        terminal = json.loads(receipt.read_bytes())
        assert terminal["contract_sha256"] == CONTRACT
        result["transaction_status"] = terminal["status"]
        if status == "completed" and terminal["status"] == "physical_accounting_resume_completed":
            inventory = json.loads((unpacked / "output/files.json").read_bytes())
            assert not layout["identical_original_references"]
            assert inventory == {key.removeprefix("output/"): value for key, value in files.items()
                                 if key.startswith("output/") and key != "output/files.json"}
            db = unpacked / "output/diagnostic-copy.sqlite"
            assert terminal["events"] == 310 and terminal["resumed_events"] == 37
            assert terminal["factor_rows"] == 39484 and terminal["previous_events_exactly_preserved"] == 273
            contract = json.loads((ROOT / "single-event-contract.json").read_bytes())
            assert terminal["previous_event_bytes_sha256"] == contract["verified_history_sha256"]
            timings = [json.loads(line) for line in (db.parent / "resumed-events.jsonl").read_bytes().splitlines()]
            assert [item["ordinal"] for item in timings] == list(range(273, 310))
            assert all(0 <= item["physical_prefix_records"] <= 1_000_000
                       and item["physical_prefix_records"] <= item["logical_prefix_records"]
                       for item in timings)
            import sqlite3
            from run_single_event import old_event_digest
            connection = sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1", uri=True)
            try:
                assert connection.execute("PRAGMA quick_check").fetchone() == ("ok",)
                assert connection.execute("SELECT count(*) FROM events").fetchone() == (310,)
                assert connection.execute("SELECT count(*) FROM observations").fetchone() == (39484,)
                committed = connection.execute(
                    "SELECT ordinal, event_id FROM events WHERE ordinal >= 273 ORDER BY ordinal"
                ).fetchall()
                assert committed == [(item["ordinal"], item["event_id"]) for item in timings]
                assert old_event_digest(connection, 273) == contract["verified_history_sha256"]
            finally:
                connection.close()
            result.update(production_readback_passed=True, final_database_sha256=digest(db),
                          resumed_events_reverified=len(timings), independent_acceptance_pending=True)

    with (out / "collection.json").open("x") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
