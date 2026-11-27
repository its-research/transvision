"""Independent ClearML container entry for reading a completed synthetic admission."""
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sqlite3
import tempfile
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

BINDING = {
    "producer_id": "__VERIFIED_PRODUCER_ID__",
    "producer_entry_sha256": "__VERIFIED_PRODUCER_ENTRY_SHA256__",
    "expected_negative_exit": 37,
    "expected_read_only_paths": ["/teacher2027-original",
                                 "/clearml_agent_cache/rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c"],
}
GPU_UUIDS = {
    "GPU-4c2f5864-985f-a768-63f4-8e018a8722fb", "GPU-decfb0b5-3433-6a46-d51f-e3e295928133",
    "GPU-fb345e2e-e231-9037-fbd3-ba0218db9997", "GPU-fca4bf43-c561-4454-5a83-74680cf58784",
}

WORKER = "10.100.34.18-A100:gpu4,5,6,7"
NAME = "teacher2027 A100 independent split GPU preparation and sealed CPU readback __SHORT_PRODUCER_ID__ once"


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


def verify_device_result(data, base):
    expected_writes = {str(base / "external-canary" / item): errno.EACCES for item in ("sentinel", "new")}
    expected_writes["/dev/zero"] = errno.EACCES
    require(data["write_denied"] == expected_writes and all(type(v) is int for v in data["write_denied"].values()),
            "missing outside-output or other-device denial")
    device_denials = {"/dev/" + name + ":" + mode: errno.EACCES for name in
                      ("nvidia4","nvidia5","nvidia6","nvidia7","nvidiactl","nvidia-uvm")
                      for mode in ("read","read_write")}
    require(data["gpu_access_denied"] == device_denials and all(type(v) is int for v in data["gpu_access_denied"].values()),
            "GPU character devices must be unavailable in the scientific child")
    nested = data["descendant_checks"]
    require(nested == {"denied": data["denied"], "write_denied": expected_writes, "gpu_access_denied": device_denials} and
            all(type(v) is int for checks in nested.values() for v in checks.values()),
            "descendant denials differ")
    require(data["external_sentinel_unchanged"] is True, "outside sentinel changed")
    prep = data["prep"]
    require(type(data["prep_exit"]) is int and data["prep_exit"] == 0 and prep["phase"] == "preparation"
            and prep["physical_uuids"] == sorted(GPU_UUIDS) and prep["assigned_compute_processes"] == []
            and type(prep["cuda_devices"]) is int and prep["cuda_devices"] == 4
            and prep == json.loads(data["prep_stdout"].splitlines()[-1]), "preparation evidence mismatch")
    require(data["sealed_child_uses_cuda"] is False and data["sealed_child_numeric"] ==
            {"sqlite_rows": 3, "sqlite_sum": 6, "dot": 11.0}, "sealed SQLite or NumPy computation mismatch")
    rows = prep["gpu_results"]
    require(len(rows) == 4 and {g["uuid"] for g in rows} == GPU_UUIDS and
            all(type(g["ordinal"]) is int and g["ordinal"] == i and g["name"] == "NVIDIA A100-PCIE-40GB" and
                type(g["result"]) in (int, float) and g["result"] == (i + 2) ** 2 for i, g in enumerate(rows)),
            "physical GPU binding or arithmetic mismatch")
    proof = {}
    for mode in ("negative", "positive"):
        headers = [json.loads(line)["child_restrictions"] for line in data[mode + "_stderr"].splitlines()
                   if line.startswith('{"child_restrictions":')]
        require(len(headers) == 1, "missing launcher evidence")
        security = headers[0]
        require(security["landlock_abi"] >= 5 and security["uid"] == security["gid"] == 65534 and
                security["all_socket_creation_denied"] is True and
                security["writable_paths"] == [str(base / "child")] and
                security["after"]["NoNewPrivs"] == "1" and security["after"]["Seccomp"] == "2" and
                all(int(security["after"][cap], 16) == 0 for cap in ("CapInh","CapPrm","CapEff","CapAmb")),
                "restriction evidence mismatch")
        devices = security["approved_character_devices"]
        require(devices == {"/dev/null": [1, 3]}, "unexpected scientific child device exception")
        proof[mode] = devices
    require(proof["positive"] == proof["negative"], "device rules changed between controls")
    witness = json.loads(data["positive_stdout"].splitlines()[-1])
    require(all(data[k] == witness[k] for k in ("denied", "write_denied", "descendant_checks", "descendant_ok",
                                                "gpu_access_denied", "sealed_child_uses_cuda", "sealed_child_numeric", "sha256")),
            "child stdout differs from registered evidence")
    return proof["positive"]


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
    require(data["numeric"] is False and data["synthetic_only"] is True, "wrong admission scope")
    socket_cases = {key: errno.EPERM for key in ("tcp4", "tcp6", "udp", "unix", "netlink")}
    require(data["denied"] == socket_cases and all(type(v) is int for v in data["denied"].values()),
            "missing socket denial evidence")
    require(data["read_only_paths"] == BINDING["expected_read_only_paths"]
            and bool(data["read_only_paths"]), "read-only source evidence mismatch")
    base = Path("/clearml_agent_cache") / ("teacher2027-process-gate-" + producer_id)
    mounts = [line for line in Path("/proc/self/mountinfo").read_text().splitlines()
              if line.split()[4] == str(base)]
    require(len(mounts) == 1 and "ro" in mounts[0].split()[5].split(",") and " - xfs " in mounts[0],
            "reader mount is not an independent read-only XFS bind")
    devices = verify_device_result(data, base)
    sentinel = base / "external-canary" / "sentinel"
    expected = b"external write canary"
    require(sentinel.resolve(strict=True) == sentinel and stat.S_ISREG(sentinel.lstat().st_mode)
            and sentinel.stat().st_size == len(expected), "invalid sentinel on shared storage")
    with sentinel.open("rb") as stream:
        require(stream.read(len(expected) + 1) == expected, "external sentinel readback differs")
    require(not os.path.lexists(base / "external-canary" / "new"), "external write created a file")
    database = base / "child" / "canary.sqlite"
    require(database.resolve(strict=True) == database and stat.S_ISREG(database.stat().st_mode)
            and 0 < database.stat().st_size <= 2**20, "invalid SQLite canary")
    database_sha = hashlib.sha256(database.read_bytes()).hexdigest()
    with sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        require(conn.execute("pragma integrity_check").fetchall() == [("ok",)] and
                conn.execute("select x from samples order by x").fetchall() == [(1,), (2,), (3,)],
                "independent SQLite canary readback mismatch")
    require(hashlib.sha256(database.read_bytes()).hexdigest() == database_sha, "SQLite canary changed during readback")
    witness = base / "child" / "witness.bin"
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
                  approved_devices=devices, prep_gpu_results=data["prep"]["gpu_results"], prep_exit=data["prep_exit"],
                  prep_physical_uuids=data["prep"]["physical_uuids"], prep_assigned_compute_processes=[],
                  sealed_child_uses_cuda=False, sealed_child_numeric=data["sealed_child_numeric"],
                  gpu_access_denied=data["gpu_access_denied"], independent_sqlite_sha256=database_sha,
                  denied=data["denied"],
                  write_denied=data["write_denied"], descendant_checks=data["descendant_checks"],
                  independently_read_external_sentinel=True, witness_mount_read_only_xfs=True,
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
