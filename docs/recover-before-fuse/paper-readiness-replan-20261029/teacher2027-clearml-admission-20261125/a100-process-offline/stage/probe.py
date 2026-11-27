"""One connected ClearML preparation stage. Register this entire file as script.diff."""
import base64
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit

import requests
from clearml import Task
from clearml.backend_api.session import Session

NAME = "teacher2027 A100 stage pinned oracle for process isolation once"
WORKER = "10.100.34.18-A100:gpu4,5,6,7"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
ORACLE_TASK = "98b1b028defb433a947781c9b0b0c59f"
KEY = "teacher2027-final-oracle-inputs"
PACKAGE_SHA = "3d4cbe7700a13f18767ec7f7964d1d3bb1fdc46c15872a4c042d6bfa1fd6ee48"
PACKAGE_BYTES = 3053823815
EXPANDED_BYTES = 3199895655
MEMBER_MANIFEST_SHA = "cb598a9f7c6216063ca4173fe778e8967bd7d2156ca3a77fe609e2d4b61d6c6a"
RECEIVER_SHA = "d58194c781d28a4343cf0056e3e4c08ac51418742621005860d8ea65500a7307"
RECEIVER_B64 = 'IiIiVmFsaWRhdGUgYW5kIGV4dHJhY3QgdGhlIHBpbm5lZCB0ZWFjaGVyMjAyNyBvcmFjbGUgaW5wdXRzIGluIGEgZnJlc2ggZGlyZWN0b3J5LiIiIgppbXBvcnQgYXJncGFyc2UKaW1wb3J0IGhhc2hsaWIKaW1wb3J0IGpzb24KZnJvbSBwYXRobGliIGltcG9ydCBQYXRoLCBQdXJlUG9zaXhQYXRoCmltcG9ydCBzaHV0aWwKaW1wb3J0IHRhcmZpbGUKClNIQSA9ICIzZDRjYmU3NzAwYTEzZjE4NzY3ZWM3Zjc5NjRkMWQzYmIxZmRjNDZjMTU4NzJhNGMwNDJkNmJmYTFmZDZlZTQ4IgpTSVpFID0gMzA1MzgyMzgxNQpNQU5JRkVTVF9TSEEgPSAiY2I1OThhOWY3YzYyMTYwNjNjYTQxNzNmZTc3OGU4OTY3YmQ3ZDIxNTZjYTNhNzdmZTYwOWUyZDRiNjFkNmM2YSIKQ09VTlQgPSAzMjc0OAoKCmRlZiBmaWxlX3NoYShwYXRoKToKICAgIHdpdGggcGF0aC5vcGVuKCJyYiIpIGFzIHN0cmVhbToKICAgICAgICByZXR1cm4gaGFzaGxpYi5maWxlX2RpZ2VzdChzdHJlYW0sICJzaGEyNTYiKS5oZXhkaWdlc3QoKQoKCmRlZiBtZW1iZXJfcGF0aChuYW1lKToKICAgIHBhdGggPSBQdXJlUG9zaXhQYXRoKG5hbWUpCiAgICBhc3NlcnQgbmFtZSBhbmQgc3RyKHBhdGgpID09IG5hbWUgYW5kIG5vdCBwYXRoLmlzX2Fic29sdXRlKCkKICAgIGFzc2VydCAiLi4iIG5vdCBpbiBwYXRoLnBhcnRzIGFuZCBwYXRoLnBhcnRzWzBdIGluIHsib3JhY2xlLW5hbWVzcGFjZSIsICJydW5uZXIiLCAiaW5wdXRzIn0KICAgIHJldHVybiBwYXRoCgoKZGVmIHVucGFjayhwYWNrYWdlLCBvdXRwdXQsIHJlc2VydmVfYnl0ZXMpOgogICAgYXNzZXJ0IG5vdCBhbnkocC5pc19zeW1saW5rKCkgZm9yIHAgaW4gKG91dHB1dCwgKm91dHB1dC5wYXJlbnRzKSkKICAgIGFzc2VydCBwYWNrYWdlLmlzX2ZpbGUoKSBhbmQgcGFja2FnZS5zdGF0KCkuc3Rfc2l6ZSA9PSBTSVpFIGFuZCBmaWxlX3NoYShwYWNrYWdlKSA9PSBTSEEKICAgIHdpdGggdGFyZmlsZS5vcGVuKHBhY2thZ2UsICJyOmd6IikgYXMgYXJjaGl2ZToKICAgICAgICBtZW1iZXJzID0gYXJjaGl2ZS5nZXRtZW1iZXJzKCkKICAgICAgICBhc3NlcnQgbGVuKG1lbWJlcnMpID09IENPVU5UICsgMSBhbmQgYWxsKG0uaXNmaWxlKCkgZm9yIG0gaW4gbWVtYmVycykKICAgICAgICBieV9uYW1lID0ge20ubmFtZTogbSBmb3IgbSBpbiBtZW1iZXJzfQogICAgICAgIGFzc2VydCBsZW4oYnlfbmFtZSkgPT0gbGVuKG1lbWJlcnMpCiAgICAgICAgbWFuaWZlc3RfbWVtYmVyID0gYnlfbmFtZS5wb3AoIm1lbWJlci1zaGEyNTYuanNvbiIpCiAgICAgICAgYXNzZXJ0IG1hbmlmZXN0X21lbWJlci5zaXplIDwgMjAgKiAxMDI0KioyCiAgICAgICAgd2l0aCBhcmNoaXZlLmV4dHJhY3RmaWxlKG1hbmlmZXN0X21lbWJlcikgYXMgc3RyZWFtOgogICAgICAgICAgICByYXcgPSBzdHJlYW0ucmVhZCgpCiAgICAgICAgYXNzZXJ0IGhhc2hsaWIuc2hhMjU2KHJhdykuaGV4ZGlnZXN0KCkgPT0gTUFOSUZFU1RfU0hBCiAgICAgICAgZXhwZWN0ZWQgPSBqc29uLmxvYWRzKHJhdykKICAgICAgICBhc3NlcnQgZXhwZWN0ZWQua2V5cygpID09IGJ5X25hbWUua2V5cygpIGFuZCBsZW4oZXhwZWN0ZWQpID09IENPVU5UCiAgICAgICAgZm9yIG5hbWUsIG1lbWJlciBpbiBieV9uYW1lLml0ZW1zKCk6CiAgICAgICAgICAgIG1lbWJlcl9wYXRoKG5hbWUpCiAgICAgICAgICAgIGFzc2VydCBtZW1iZXIuc2l6ZSA9PSBleHBlY3RlZFtuYW1lXVsiYnl0ZXMiXQogICAgICAgIGFzc2VydCBzaHV0aWwuZGlza191c2FnZShvdXRwdXQucGFyZW50KS5mcmVlID49IHN1bShtLnNpemUgZm9yIG0gaW4gbWVtYmVycykgKyByZXNlcnZlX2J5dGVzCiAgICAgICAgb3V0cHV0Lm1rZGlyKCkKICAgICAgICBmb3IgbmFtZSwgbWVtYmVyIGluIGJ5X25hbWUuaXRlbXMoKToKICAgICAgICAgICAgdGFyZ2V0ID0gb3V0cHV0LmpvaW5wYXRoKCptZW1iZXJfcGF0aChuYW1lKS5wYXJ0cykKICAgICAgICAgICAgdGFyZ2V0LnBhcmVudC5ta2RpcihwYXJlbnRzPVRydWUsIGV4aXN0X29rPVRydWUpCiAgICAgICAgICAgIGRpZ2VzdCA9IGhhc2hsaWIuc2hhMjU2KCkKICAgICAgICAgICAgd2l0aCBhcmNoaXZlLmV4dHJhY3RmaWxlKG1lbWJlcikgYXMgc291cmNlLCB0YXJnZXQub3BlbigieGIiKSBhcyBkZXN0OgogICAgICAgICAgICAgICAgZm9yIGJsb2NrIGluIGl0ZXIobGFtYmRhOiBzb3VyY2UucmVhZCg0ICogMTAyNCoqMiksIGIiIik6CiAgICAgICAgICAgICAgICAgICAgZGlnZXN0LnVwZGF0ZShibG9jaykKICAgICAgICAgICAgICAgICAgICBkZXN0LndyaXRlKGJsb2NrKQogICAgICAgICAgICBhc3NlcnQgdGFyZ2V0LnN0YXQoKS5zdF9zaXplID09IG1lbWJlci5zaXplIGFuZCBkaWdlc3QuaGV4ZGlnZXN0KCkgPT0gZXhwZWN0ZWRbbmFtZV1bInNoYTI1NiJdCiAgICAgICAgYXNzZXJ0IHBhY2thZ2Uuc3RhdCgpLnN0X3NpemUgPT0gU0laRSBhbmQgZmlsZV9zaGEocGFja2FnZSkgPT0gU0hBCiAgICAgICAgKG91dHB1dCAvICJtZW1iZXItc2hhMjU2Lmpzb24iKS53cml0ZV9ieXRlcyhyYXcpCiAgICAgICAgd2l0aCAob3V0cHV0IC8gInJlY2VpdmUtcHJvb2YuanNvbiIpLm9wZW4oIngiKSBhcyBzdHJlYW06CiAgICAgICAgICAgIGpzb24uZHVtcCh7InBhY2thZ2Vfc2hhMjU2IjogU0hBLCAibWFuaWZlc3Rfc2hhMjU2IjogTUFOSUZFU1RfU0hBLAogICAgICAgICAgICAgICAgICAgICAgICJwYXlsb2FkX21lbWJlcnNfdmVyaWZpZWQiOiBDT1VOVH0sIHN0cmVhbSwgaW5kZW50PTIpCgoKaWYgX19uYW1lX18gPT0gIl9fbWFpbl9fIjoKICAgIHBhcnNlciA9IGFyZ3BhcnNlLkFyZ3VtZW50UGFyc2VyKGRlc2NyaXB0aW9uPV9fZG9jX18pCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLXBhY2thZ2UiLCB0eXBlPVBhdGgsIHJlcXVpcmVkPVRydWUpCiAgICBwYXJzZXIuYWRkX2FyZ3VtZW50KCItLW91dHB1dCIsIHR5cGU9UGF0aCwgcmVxdWlyZWQ9VHJ1ZSkKICAgIHBhcnNlci5hZGRfYXJndW1lbnQoIi0tcmVzZXJ2ZS1ieXRlcyIsIHR5cGU9aW50LCByZXF1aXJlZD1UcnVlKQogICAgYXJncyA9IHBhcnNlci5wYXJzZV9hcmdzKCkKICAgIGFzc2VydCBhcmdzLnJlc2VydmVfYnl0ZXMgPj0gMAogICAgdW5wYWNrKGFyZ3MucGFja2FnZSwgYXJncy5vdXRwdXQuYWJzb2x1dGUoKSwgYXJncy5yZXNlcnZlX2J5dGVzKQo='
CACHE = Path("/clearml_agent_cache")
HEADROOM = 64 * 1024**2


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def artifact_registration():
    publisher = Task.get_task(task_id=ORACLE_TASK)
    publisher.reload()
    require(str(publisher.status) == "completed", "oracle publication not complete")
    a = publisher.artifacts[KEY]
    url = urlsplit(a.url)
    require(url.scheme == "http" and url.netloc in {"10.100.34.118:8081", "10.100.35.118:8081"}
            and not url.query and not url.fragment, "unexpected registered ClearML files host")
    require(a.hash == PACKAGE_SHA and a.size == PACKAGE_BYTES, "oracle publication changed")
    return {"task": ORACLE_TASK, "key": KEY, "url": a.url, "sha256": a.hash, "bytes": a.size}


def publish_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def fetch(path, registration):
    endpoint = urlsplit(Session.get_files_server_host())
    require(endpoint.scheme == "http" and endpoint.netloc in {"10.100.34.118:8081", "10.100.35.118:8081"}
            and endpoint.path in ("", "/"), "unexpected configured ClearML files host")
    url = urlsplit(registration["url"])._replace(netloc=endpoint.netloc).geturl()
    digest = hashlib.sha256()
    count = 0
    with requests.get(url, headers=Session().add_auth_headers({"Accept-Encoding": "identity"}),
                      stream=True, allow_redirects=False, timeout=(15, 90)) as response:
        require(response.status_code == 200, "ClearML oracle download HTTP " + str(response.status_code))
        with path.open("xb") as dst:
            for chunk in response.iter_content(8 * 1024**2):
                count += len(chunk)
                require(count <= PACKAGE_BYTES, "oracle exceeds registered byte count")
                dst.write(chunk)
                digest.update(chunk)
            dst.flush()
            os.fsync(dst.fileno())
    require((count, digest.hexdigest()) == (PACKAGE_BYTES, PACKAGE_SHA), "oracle complete EOF/SHA mismatch")


def run(task, root):
    registration = artifact_registration()
    require(shutil.disk_usage(root).free >= PACKAGE_BYTES + EXPANDED_BYTES + HEADROOM,
            "insufficient current XFS space for archive and verified expansion")
    source = base64.b64decode(RECEIVER_B64, validate=True)
    require(hashlib.sha256(source).hexdigest() == RECEIVER_SHA, "frozen receiver source pin")
    receiver = root / "receive_final_oracle_package_prepared.py"
    with receiver.open("xb") as f:
        f.write(source)
    archive = root / "oracle-inputs.tar.gz"
    fetch(archive, registration)
    expanded = root / "expanded"
    command = [sys.executable, "-IB", str(receiver), "--package", str(archive), "--output", str(expanded),
               "--reserve-bytes", str(HEADROOM)]
    with (root / "receiver.stdout").open("xb") as stdout, (root / "receiver.stderr").open("xb") as stderr:
        process = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
    publish_json(root / "receiver-exit.json", {"returncode": process.returncode})
    require(process.returncode == 0, "frozen receiver failed: " + str(process.returncode))
    proof = json.loads((expanded / "receive-proof.json").read_bytes())
    require(proof == {"package_sha256": PACKAGE_SHA, "manifest_sha256": MEMBER_MANIFEST_SHA,
                      "payload_members_verified": 32748}, "incomplete frozen receiver evidence")
    manifest = (expanded / "member-sha256.json").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MEMBER_MANIFEST_SHA, "bad expanded manifest")
    paths = ("oracle-namespace", "runner", "inputs")
    require(all((expanded / p).is_dir() for p in paths), "missing expected package roots")
    require(artifact_registration() == registration, "oracle registration changed during staging")
    # This private archive duplicates the verified registration. Keep the expanded
    # inputs, frozen receiver, member manifest and receipts on the worker XFS.
    archive.unlink()
    report = {"task_id": task.id, "worker": WORKER, "image": IMAGE, "registered": registration,
              "receiver_sha256": RECEIVER_SHA, "receiver_exit": process.returncode, "receive_proof": proof,
              "expanded_paths": {p: str(expanded / p) for p in paths},
              "cache_relative_root": str(root.relative_to(CACHE)),
              "mount_as": {"oracle-namespace": "/Volumes/Data/test/recover-before-fuse",
                           "inputs": "/inputs"}, "numerical_started": False}
    receipt = root / "oracle-preparation.json"
    publish_json(receipt, report)
    require(task.upload_artifact("oracle-preparation", artifact_object=receipt, wait_on_upload=True, retries=0),
            "preparation receipt upload failed")
    print(json.dumps(report), flush=True)


def main():
    require(sys.platform == "linux" and not sys.flags.optimize, "Linux assertions enabled required")
    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics", task_name=NAME,
                     reuse_last_task_id=False, auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     output_uri="http://10.100.34.118:8081")
    task.reload()
    require(task.id == os.environ.get("CLEARML_TASK_ID") and task.data.last_worker == WORKER and
            task.data.to_dict()["container"]["image"] == IMAGE, "unexpected task, worker or image")
    require(hashlib.sha256(Path(__file__).read_bytes()).digest() ==
            hashlib.sha256(task.data.script.diff.encode()).digest(), "registered preparation entry changed")
    mounts = [r for r in Path("/proc/self/mountinfo").read_text().splitlines() if r.split()[4] == str(CACHE)]
    require(len(mounts) == 1 and " - xfs " in mounts[0] and "rw" in mounts[0].split()[5].split(","),
            "cache must be actual RW XFS")
    root = CACHE / ("teacher2027-oracle-for-isolated-numeric-" + task.id)
    root.mkdir(mode=0o700, exist_ok=False)
    try:
        run(task, root)
    except Exception as exc:
        path = root / "preparation-failure.json"
        publish_json(path, {"task_id": task.id, "type": type(exc).__name__, "error": str(exc),
                            "work_dir": str(root), "numerical_started": False})
        task.upload_artifact("preparation-failure", artifact_object=path, wait_on_upload=True, retries=0)
        for log in ("receiver.stdout", "receiver.stderr", "receiver-exit.json"):
            if (root / log).is_file():
                task.upload_artifact(log, artifact_object=root / log, wait_on_upload=True, retries=0)
        raise
    task.close()


if __name__ == "__main__":
    main()
