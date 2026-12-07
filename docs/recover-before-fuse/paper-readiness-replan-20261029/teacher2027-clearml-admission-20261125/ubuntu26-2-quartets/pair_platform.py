"""Common resource and provenance gates for the first teacher2027 quartet."""

from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

CACHE = Path("/clearml_agent_cache")
HOST_CACHE = Path("/root/.clearml/cache")
ORACLE_ALIAS = Path("/Volumes/Data/test/recover-before-fuse")
CODE_ALIAS = Path("/teacher2027-code")
EVIDENCE_ALIAS = Path("/teacher2027-evidence")
INPUT_ALIAS = Path("/inputs")
WORKER = "ubuntu26-2:gpu4,5,6,7"
QUEUE = "fba9d89ec29e485a9f35df12dd7639ad"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
PROJECT = "Thesis/Recover-Before-Fuse/Diagnostics"
FILES_URI = "http://10.100.34.118:8081"
PREFLIGHT_ID = "41318ec7f8b145fcb0769b5310d0116b"
PREFLIGHT_ENTRY = "4f55f9c6981b3af86f5709bc1030af985e1c740abb5a32bd7fc1afd4d42335ea"
PREFLIGHT_REPORT = "1cfa47dd1e2676994959b4e48e35e3f38acd15fc0e143074abc6257080acc6db"
BASELINE_PIN = "288f8892b74324da03492cbda2e655083db61758c147b90c3005df5db7c97a30"
OPTIMIZED_PIN = "40ca690e1bf74a9c510b337091e8e35b91220d994234113b2086c082fe63ce2f"
PREREQUISITE_PIN = "184c6efe3395a07dfeab4f0f2756e5e734f809773df7c1ff891bb688baf4da6b"
GIB = 2**30
SEQUENCES = ("0025", "0033", "0016", "0018")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def emit(phase, **data):
    print(json.dumps({"at": datetime.now(timezone.utc).isoformat(), "phase": phase, **data},
                     allow_nan=False), flush=True)


def task_identity(task, name):
    task.reload()
    assert task.name == name and task.id == os.environ["CLEARML_TASK_ID"]
    assert task.data.last_worker == WORKER and task.data.to_dict()["container"]["image"] == IMAGE


def mount_rows():
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        lhs, rhs = left.split(), right.split()
        yield Path(lhs[4]), lhs[5].split(","), rhs[0], lhs[3]


def cache_admission(required_bytes, minimum_cpus, memory_bytes):
    from quartet import observed_resources

    rows = [(flags, kind, root) for path, flags, kind, root in mount_rows() if path == CACHE]
    assert len(rows) == 1 and "rw" in rows[0][0] and rows[0][1] in {"ext4", "xfs"}, rows
    assert CACHE.resolve(strict=True) == CACHE
    r = observed_resources()
    free = shutil.disk_usage(CACHE).free
    assert r["effective_logical_cpus"] >= minimum_cpus and r["available_memory_bytes"] >= memory_bytes, r
    assert free >= required_bytes, (free, required_bytes)
    return dict(r, free_bytes=free, required_free_bytes=required_bytes, filesystem=rows[0][1],
                mount_root=rows[0][2], minimum_logical_cpus=minimum_cpus, minimum_available_bytes=memory_bytes)


def physical_admission(own):
    from clearml.backend_api.session import Session

    response = Session().send_request("workers", "get_all", json={}, async_enable=False)
    response.raise_for_status()
    active = []
    for row in response.json()["data"]["workers"]:
        other = (row.get("task") or {}).get("id")
        if row["id"].startswith("ubuntu26-2:") and other not in (None, own):
            assert ":gpu" in row["id"] and set(row["id"].split(":gpu")[1].split(",")).isdisjoint({"4","5","6","7"})
            active.append(row["id"])
    def smi(query):
        out = subprocess.check_output(["nvidia-smi", "--query-" + query, "--format=csv,noheader,nounits"],
                                      text=True, timeout=15)
        return [[s.strip() for s in fields] for fields in csv.reader(out.splitlines()) if fields]
    gpus = smi("gpu=uuid,index")
    assert len(gpus) == 4 and len({row[0] for row in gpus}) == 4 and all(row[0].startswith("GPU-") for row in gpus), gpus
    allowed = {row[0] for row in gpus}
    assert not [row for row in smi("compute-apps=gpu_uuid,pid") if row[0] in allowed]
    return {"current_other_workers": active, "visible_gpu_uuids": sorted(allowed), "gpu_computation_requested": False}


def small_readback(task, key, sha, destination, *, status="completed"):
    """Authenticate, stream to EOF and recheck the same case-specific registration."""
    from clearml.backend_api.session import Session
    import requests
    from urllib.parse import urlsplit

    task.reload()
    assert str(task.status) == status
    item = task.artifacts[key]
    registered = (item.url, item.size, item.hash)
    url, size, observed = registered
    assert type(size) is int and 0 < size <= 128 * 1024**2 and observed == sha
    uri = urlsplit(url)
    host = urlsplit(Session.get_files_server_host())
    allowed = {"10.100.34.118:8081", "10.100.35.118:8081"}
    assert uri.scheme == host.scheme == "http" and uri.netloc in allowed and host.netloc in allowed
    assert not uri.query and not uri.fragment
    target = uri._replace(netloc=host.netloc).geturl()
    h = hashlib.sha256()
    total = 0
    with requests.Session() as transport:
        transport.trust_env = False
        with transport.get(target, headers=Session().add_auth_headers({"Accept-Encoding":"identity"}),
                           stream=True, allow_redirects=False, timeout=(15,90)) as response:
            assert response.status_code == 200, response.status_code
            with destination.open("xb") as stream:
                for block in response.iter_content(1024**2):
                    total += len(block)
                    assert total <= size
                    h.update(block)
                    stream.write(block)
    assert total == size and h.hexdigest() == sha
    task.reload()
    item = task.artifacts[key]
    assert str(task.status) == status and registered == (item.url,item.size,item.hash)
    return {"task": task.id, "key": key, "bytes": size, "sha256": sha}


def upload(task, key, path):
    assert task.upload_artifact(key, artifact_object=str(path), wait_on_upload=True, retries=0), key


def startup_clock():
    return {"start_utc":datetime.now(timezone.utc).isoformat(), "start_monotonic":time.monotonic()}


def elapsed(clock):
    return dict(clock, elapsed_seconds=time.monotonic()-clock["start_monotonic"])
