"""Collect one completed A100 reference run and independently check stored bytes.

Uses local disk, never modifies a ClearML task, and preserves partial downloads
on failure. Completion of this program proves only parity with the 112 reference.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

TASKS = {
    "85a82005271a4faeb2f01a9346736c42",
    "d3c4da00634f4d6089fd21d26f779b0a",
}
REFERENCE_SHA = "42ffd8a2bc8ef5134ae8d5bae3b7665e7d05912797f71466160998354d55a9c0"
REFERENCE_SIZE = 174531412
REQUIRED_ARTIFACTS = {
    "candidate.sqlite", "result.json", "progress.jsonl", "native.so",
    "native-equivalence.json", "resource-admission.json", "resource-usage.json",
}
REFERENCE_URL = (
    "http://10.100.34.118:8081/rbf-validation/reference-112-v2-20261020/"
    + REFERENCE_SHA + ".jsonl.gz"
)


def manifest(task):
    if str(task.status) != "completed":
        raise ValueError("Task is not completed; no output directory created")
    result = {}
    for artifact in task.data.execution.artifacts:
        row = artifact.to_dict()
        name = row["key"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Unsafe artifact name")
        if name in {"download-receipt.json", "reference452.jsonl.gz", "independent-parity.json"} or name.endswith(".partial"):
            raise ValueError("Artifact collides with local evidence files")
        if name in result:
            raise ValueError("Duplicate artifact")
        if not re.fullmatch("[0-9a-f]{64}", row.get("hash", "")):
            raise ValueError("Missing registered SHA256")
        if not isinstance(row.get("content_size"), int) or row["content_size"] < 0:
            raise ValueError("Missing registered size")
        result[name] = {key: row[key] for key in ("uri", "hash", "content_size")}
    if not REQUIRED_ARTIFACTS <= result.keys():
        raise ValueError("Terminal artifacts incomplete")
    if any(name.endswith(("-journal", "-wal", "-shm")) for name in result):
        raise ValueError("SQLite transaction sidecar requires separate audit")
    if any("failure" in name for name in result):
        raise ValueError("Failure artifact requires investigation")
    return result


def download(http, url, target, expected_sha, expected_size):
    digest = hashlib.sha256()
    size = 0
    partial = target.with_name(target.name + ".partial")
    with http.get(url, stream=True, timeout=(15, 60)) as response:
        response.raise_for_status()
        with partial.open("xb") as stream:
            for block in response.iter_content(1024 * 1024):
                size += len(block)
                if size > expected_size:
                    raise ValueError("Download exceeds registered size")
                digest.update(block)
                stream.write(block)
    if size != expected_size or digest.hexdigest() != expected_sha:
        raise ValueError("Full-byte download size/SHA mismatch")
    partial.rename(target)
    return {"bytes": size, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests

    task = Task.get_task(task_id=args.task)
    artifacts = manifest(task)
    # Includes all artifacts and the compressed reference; comparison streams
    # the reference and does not extract it to disk.
    required = sum(row["content_size"] for row in artifacts.values()) + REFERENCE_SIZE
    if shutil.disk_usage(args.output.parent).free <= required + 8 * 1024**3:
        raise ValueError("Insufficient local disk with 8 GiB free floor")
    args.output.mkdir(exist_ok=False)
    receipt = {
        "task": args.task, "status": "completed",
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "registered_artifacts": artifacts, "downloads": {},
        "full_scientific_acceptance": False,
    }
    receipt_path = args.output / "download-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2))
    session = Session()
    with requests.Session() as http:
        http.headers.update(session.add_auth_headers({}))
        for name, row in artifacts.items():
            receipt["downloads"][name] = download(
                http, row["uri"], args.output / name, row["hash"], row["content_size"]
            )
            receipt_path.write_text(json.dumps(receipt, indent=2))
        reference = args.output / "reference452.jsonl.gz"
        receipt["reference"] = download(
            http, REFERENCE_URL, reference, REFERENCE_SHA, REFERENCE_SIZE
        )
    fresh = Task.get_task(task_id=args.task)
    if manifest(fresh) != artifacts:
        raise ValueError("Terminal task artifact manifest changed during download")
    verifier = Path(__file__).with_name("verify_downloaded_reference_parity.py")
    result = subprocess.run(
        [sys.executable, str(verifier), "--database", str(args.output / "candidate.sqlite"),
         "--reference", str(reference), "--producer-result", str(args.output / "result.json"),
         "--artifact-sha256", artifacts["candidate.sqlite"]["hash"]],
        capture_output=True, text=True, check=True,
    )
    parity = json.loads(result.stdout)
    (args.output / "independent-parity.json").write_text(json.dumps(parity, indent=2))
    receipt["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    receipt["verifier_sha256"] = hashlib.sha256(verifier.read_bytes()).hexdigest()
    receipt["independent_stored_output_readback_passed"] = True
    receipt_path.write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"task": args.task, "readback_passed": True,
                      "full_scientific_acceptance": False}))


if __name__ == "__main__":
    main()
