"""Read back the approved physical-accounting event and verify its SQLite result."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile

from clearml import Task
from clearml.backend_api.session import Session
import requests

ROOT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110/physical-accounting-event272-candidate-20261112")
FAILURE = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
TASK = "f4b6209084384641bfa29216a8c63b2e"
CONTRACT = "3cae412156f506f818390e47f797d5eeabf2701915f576ce63c6845e8c063db2"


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
    assert shutil.disk_usage(FAILURE).free > 8 * 1024**3
    out = FAILURE / "physical-event272-registered-readback"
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
        for member in tar:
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
        if status == "completed" and terminal["status"] == "physical_accounting_event_committed":
            inventory = json.loads((unpacked / "output/files.json").read_bytes())
            assert not layout["identical_original_references"]
            assert inventory == {key.removeprefix("output/"): value for key, value in files.items()
                                 if key.startswith("output/") and key != "output/files.json"}
            subprocess.run([
                sys.executable, "-B", str(ROOT / "verify_unit14_physical_event_readback_v2.py"),
                str(FAILURE / "committed.sqlite"), str(unpacked / "output/diagnostic-copy.sqlite"), str(receipt),
                str(FAILURE / "event272-structural-bound-v2/bound.json"), str(out / "independent-readback.json"),
            ], check=True)
            result["independent_readback_passed"] = True
    with (out / "collection.json").open("x") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
