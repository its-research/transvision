"""Explicit one-shot publication for the ubuntu26-2 software/resource probe."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from clearml import Task
from clearml.backend_api.session import Session

from build_preflight import build

ROOT = Path(__file__).resolve().parent
JOURNAL = ROOT / "preflight-submission.json"
REPORT = ROOT / "preflight-readback.json"
NAME = "teacher2027 ubuntu26-2 quartet resource and software admission once"
PROJECT = "Thesis/Recover-Before-Fuse/Diagnostics"
ENTRY = "teacher2027_quartet_preflight.py"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
ARGS = "-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility"
WORKER = "ubuntu26-2:gpu4,5,6,7"
QUEUE = "fba9d89ec29e485a9f35df12dd7639ad"
WHOLE = "9f096a047a6c426fae3650186aebd8ff"


def get(service, method, payload):
    response = Session().send_request(service=service, action=method, json=payload, method="post", async_enable=False)
    response.raise_for_status()
    result = response.json()
    assert result["meta"]["result_code"] == 200
    return result["data"]


def idle(own=None, *, title=NAME):
    rows = get("workers", "get_all", {})["workers"]
    waiting = [w for w in rows if not w.get("task") and QUEUE in {q["id"] for q in w["queues"]}]
    if [w["id"] for w in waiting] != [WORKER]:
        raise RuntimeError("target unavailable or another idle worker can take the task")
    age = datetime.now(timezone.utc) - datetime.fromisoformat(waiting[0]["last_report_time"])
    if not 0 <= age.total_seconds() <= 120:
        raise RuntimeError("stale worker observation")
    for row in rows:
        if row["id"].startswith("ubuntu26-2:") and row.get("task"):
            match = re.fullmatch(r"ubuntu26-2:gpu([0-9,]+)", row["id"])
            if not match or set(match[1].split(",")) & {"4", "5", "6", "7"}:
                raise RuntimeError("overlapping worker activity")
    queues = get("queues", "get_all", {"id": [QUEUE, WHOLE]})["queues"]
    if {row["id"] for row in queues} != {QUEUE, WHOLE} or any(row.get("entries") for row in queues):
        raise RuntimeError("pending competing work")
    matches = get("tasks", "get_all", {"name": "^" + re.escape(title) + "$", "only_fields": ["id"]})["tasks"]
    if {row["id"] for row in matches} != ({own} if own else set()):
        raise RuntimeError("task already registered or not bound to this intent")


def save(value, new=False):
    path = JOURNAL if new else JOURNAL.with_suffix(".tmp")
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    if not new:
        os.replace(path, JOURNAL)


def registered(task, entry):
    task.reload()
    assert task.name == NAME and task.data.script.entry_point == ENTRY and task.data.script.diff.encode() == entry
    container = task.data.to_dict()["container"]
    assert container["image"] == IMAGE and container["arguments"] == ARGS


def publish(entry, approved_sha):
    digest = hashlib.sha256(entry).hexdigest()
    if digest != approved_sha or JOURNAL.exists():
        raise RuntimeError("source SHA not approved or previous one-shot intent needs reconciliation")
    idle()
    state = {"entry_sha256": digest, "bytes": len(entry), "worker": WORKER, "queue": QUEUE,
             "task": None, "state": "create_requested", "automatic_retry": False}
    save(state, new=True)
    task = Task.create(project_name=PROJECT, task_name=NAME, task_type=Task.TaskTypes.data_processing)
    state.update(task=task.id, state="created")
    save(state)
    task.set_script(repository="", working_dir=".", entry_point=ENTRY, diff=entry.decode(), binary="python")
    task.set_packages(["clearml==2.1.5"])
    task.set_base_docker(docker_image=IMAGE, docker_arguments=ARGS)
    task.output_uri = "http://10.100.34.118:8081"
    registered(task, entry)
    state["state"] = "registered"
    save(state)
    idle(task.id)
    state["state"] = "enqueue_requested"
    save(state)
    Task.enqueue(task, queue_id=QUEUE)
    state["state"] = "submitted"
    save(state)
    return state


def collect(entry):
    state = json.loads(JOURNAL.read_bytes())
    assert hashlib.sha256(entry).hexdigest() == state["entry_sha256"]
    task = Task.get_task(task_id=state["task"])
    registered(task, entry)
    if str(task.status) != "completed":
        return {"task": task.id, "status": str(task.status), "automatic_retry": False}
    assert task.data.last_worker == state["worker"]
    sys.path.insert(0, str(ROOT.parent / "a100-process-offline/full-run"))
    from sequence_workflow import download
    artifact = task.artifacts["quartet-preflight"]
    with tempfile.TemporaryDirectory(dir=ROOT) as staging:
        target = Path(staging) / "report"
        registration = download(task, "quartet-preflight", target, artifact.hash, 128 * 1024)
        content = json.loads(target.read_bytes())
    assert content["synthetic_checks_passed"] is True
    assert content["real_inputs_opened"] is content["numerical_acceptance_started"] is False
    assert content["first_group"] == json.loads((ROOT / "first-quartet.json").read_bytes())["order"]
    evidence = {"registration": registration, "report": content, "entry_sha256": state["entry_sha256"]}
    if REPORT.exists():
        assert json.loads(REPORT.read_bytes()) == evidence
    else:
        with REPORT.open("x") as stream:
            json.dump(evidence, stream, indent=2)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--approved-sha")
    mode.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    entry = build()
    if args.approved_sha:
        value = publish(entry, args.approved_sha)
    elif args.collect:
        value = collect(entry)
    else:
        value = {"bytes": len(entry), "entry_sha256": hashlib.sha256(entry).hexdigest()}
    print(json.dumps(value, indent=2))
