"""Independent ClearML container entry for reading a completed synthetic admission."""
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

# Replace the entire assignment with a literal binding before registering this entry.
BINDING = None

WORKER = "10.100.34.18-A100:gpu4,5,6,7"
NAME = "teacher2027 A100 restricted numeric child independent admission reader once"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def member_identity(artifact):
    return artifact.url, artifact.size, artifact.hash


def read_registered(artifact):
    uri, size, expected_sha = member_identity(artifact)
    u = urlsplit(uri)
    require(u.scheme == "http" and u.netloc in {"10.100.34.118:8081", "10.100.35.118:8081"}
            and not u.query and not u.fragment, "unexpected ClearML artifact location")
    require(type(size) is int and 0 < size <= 2**20, "invalid admission evidence size")
    require(re.fullmatch("[a-f0-9]{64}", expected_sha or ""), "missing registered SHA")
    header = Session().add_auth_headers({"Accept-Encoding": "identity"})
    with requests.Session() as transport:
        transport.trust_env = False
        with transport.get(uri, headers=header, stream=True, allow_redirects=False, timeout=(10, 30)) as response:
            require(response.status_code == 200, "cannot retrieve registered admission evidence")
            raw = bytearray()
            for chunk in response.iter_content(65536):
                raw.extend(chunk)
                require(len(raw) <= size, "admission evidence exceeds registered size")
    require(len(raw) == size and hashlib.sha256(raw).hexdigest() == expected_sha,
            "registered admission bytes or SHA mismatch")
    return json.loads(raw)


def main():
    require(isinstance(BINDING, dict), "missing fixed producer binding")
    producer_id = BINDING["producer_id"]
    require(re.fullmatch("[0-9a-f]{32}", producer_id), "invalid producer ID")
    require(re.fullmatch("[0-9a-f]{64}", BINDING["producer_entry_sha256"]), "missing producer entry SHA")
    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics", task_name=NAME,
                     reuse_last_task_id=False, auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     output_uri="http://10.100.34.118:8081")
    task.reload()
    require(task.id == os.environ.get("CLEARML_TASK_ID") and task.id != producer_id
            and task.data.last_worker == WORKER, "unexpected reader execution")
    producer = Task.get_task(task_id=producer_id)
    producer.reload()
    require(str(producer.status) == "completed" and producer.data.last_worker == WORKER,
            "producer execution is incomplete or on another worker")
    entry_sha = hashlib.sha256(producer.data.script.diff.encode()).hexdigest()
    require(entry_sha == BINDING["producer_entry_sha256"], "registered producer entry differs")
    artifact = producer.artifacts["admission"]
    before = member_identity(artifact)
    data = read_registered(artifact)
    require(data["task"] == producer_id, "wrong producer evidence")
    require(type(data["actual_exit"]) is int and data["actual_exit"] == 0, "success child exit missing")
    require(type(data["negative_exit"]) is int and data["negative_exit"] == BINDING["expected_negative_exit"]
            and data["negative_exit"] != 0, "negative-control exit mismatch")
    require(data["descendant_ok"] is True and data["pass"] is True, "synthetic checks failed")
    require(data["numeric"] is False and type(data["cuda_devices"]) is int and data["cuda_devices"] == 4,
            "missing four-device synthetic result")
    socket_cases = {key: errno.EPERM for key in ("tcp4", "tcp6", "udp", "unix", "netlink")}
    require(data["denied"] == socket_cases and all(type(v) is int for v in data["denied"].values()),
            "missing socket denial evidence")
    require(data["read_only_paths"] == BINDING["expected_read_only_paths"]
            and bool(data["read_only_paths"]), "read-only source evidence mismatch")
    witness = Path("/clearml_agent_cache") / ("teacher2027-process-gate-" + producer_id) / "child" / "witness.bin"
    require(witness.resolve(strict=True) == witness, "unexpected shared witness path")
    fd = os.open(witness, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    def fingerprint(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_size == 1024, "wrong shared witness type or length")
        witness_bytes = stream.read(1025)
        require(len(witness_bytes) == 1024 and stream.read(1) == b"", "incomplete shared witness")
        require(fingerprint(st) == fingerprint(os.fstat(fd)) == fingerprint(witness.lstat()),
                "shared witness changed during readback")
    witness_sha = hashlib.sha256(witness_bytes).hexdigest()
    require(witness_sha == data["sha256"], "shared witness differs from producer digest")
    producer.reload()
    require(str(producer.status) == "completed" and member_identity(producer.artifacts["admission"]) == before,
            "producer registration changed during readback")
    result = dict(reader_id=task.id, producer_id=producer_id, producer_entry_sha256=entry_sha,
                  key="admission", bytes=before[1], sha256=before[2], full_registered_readback=True,
                  actual_exit=data["actual_exit"], negative_exit=data["negative_exit"],
                  descendant_ok=data["descendant_ok"], read_only_paths=data["read_only_paths"],
                  witness_bytes=len(witness_bytes), witness_sha256=witness_sha,
                  synthetic_only=True, numeric_acceptance=False, producer_status="completed")
    with tempfile.TemporaryDirectory() as parent:
        file = Path(parent) / "independent-admission-readback.json"
        file.write_text(json.dumps(result, indent=2) + "\n")
        require(task.upload_artifact("independent-admission-readback", artifact_object=file,
                                     wait_on_upload=True, retries=0), "reader publication failed")
        task.flush(wait_for_uploads=True)
    print(json.dumps(result), flush=True)
    task.close()


if __name__ == "__main__":
    main()
