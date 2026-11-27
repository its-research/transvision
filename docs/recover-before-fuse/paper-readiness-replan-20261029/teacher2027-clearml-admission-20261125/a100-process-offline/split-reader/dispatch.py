"""Submit one bounded metadata observation through an existing ClearML worker."""
import datetime
import hashlib
import json
import re
from pathlib import Path
import sys

from clearml import Task

sys.path.insert(0, "/private/tmp/teacher1337-review.AgSNcx3c")
from client import api, token

ROOT = Path(__file__).resolve().parent
NAME = "teacher2027 A100 independent split GPU preparation and sealed CPU readback __SHORT_PRODUCER_ID__ once"
QUEUE = "9350f33af13a448da8339eb7bea52fdf"
OVERLAP_QUEUE = "b4848a934ecc4aa6b48a80e6fc8ec602"
WORKER = "10.100.34.18-A100:gpu4,5,6,7"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"


def eligibility(own_id=None):
    workers = api("workers.get_all", {}, token)["workers"]
    selected = next(w for w in workers if w["id"] == WORKER)
    assert not selected.get("task")
    timestamp = datetime.datetime.fromisoformat(selected["last_report_time"])
    assert (datetime.datetime.now(datetime.timezone.utc) - timestamp).total_seconds() < 120
    for w in workers:
        if w["id"].startswith("10.100.34.18-A100:") and w.get("task"):
            occupied = set(w["id"].split(":gpu", 1)[1].split(","))
            assert occupied.isdisjoint({"4", "5", "6", "7"}), w["id"]
    queues = api("queues.get_all", {"id": [QUEUE, OVERLAP_QUEUE]}, token)["queues"]
    assert len(queues) == 2 and all(not q.get("entries") for q in queues)
    active = api("tasks.get_all", {"name": "teacher2027", "status": ["created", "queued", "in_progress"],
                                  "page_size": 100, "only_fields": ["id", "name", "status"]}, token)["tasks"]
    assert all(t["id"] == own_id for t in active), active
    return {"worker": selected, "queues": queues, "active_teacher_tasks": active}


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: dispatch.py VERIFIED_PRODUCER_ID VERIFIED_PRODUCER_ENTRY_SHA256")
    producer_id, entry_sha = sys.argv[1:]
    assert re.fullmatch("[0-9a-f]{32}", producer_id) and re.fullmatch("[0-9a-f]{64}", entry_sha)
    name = NAME.replace("__SHORT_PRODUCER_ID__", producer_id[:12])
    receipt = ROOT / ("submission-" + producer_id + ".json")
    if receipt.exists():
        print(receipt.read_text())
        return
    existing = api("tasks.get_all", {"name": name, "page_size": 100,
                                    "only_fields": ["id", "name", "status"]}, token)["tasks"]
    if existing:
        print(json.dumps({"existing_observation_tasks": existing}))
        return
    completed = Task.get_task(task_id=producer_id)
    completed.reload()
    assert str(completed.status) == "completed" and completed.data.last_worker == WORKER
    assert hashlib.sha256(completed.data.script.diff.encode()).hexdigest() == entry_sha
    assert "admission" in completed.artifacts
    admitted = eligibility()
    entry = ROOT / "probe.py"
    source = (entry.read_text().replace("__VERIFIED_PRODUCER_ID__", producer_id)
              .replace("__VERIFIED_PRODUCER_ENTRY_SHA256__", entry_sha)
              .replace("__SHORT_PRODUCER_ID__", producer_id[:12]))
    compile(source, entry.name, "exec")
    state = {"prepared_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "entry_sha256": hashlib.sha256(source.encode()).hexdigest(),
             "kind": "independent_registered_synthetic_evidence_and_xfs_readback",
             "automatic_retry": False, "task_id": None, "queue": QUEUE,
             "scheduler_observation": admitted, "launch_admitted": False}
    # Record creation intent before any remote mutation; ambiguous results are not retried.
    with receipt.open("x") as stream:
        json.dump(state, stream, indent=2)
    task = Task.create(project_name="Thesis/Recover-Before-Fuse/Diagnostics", task_name=name,
                       task_type=Task.TaskTypes.data_processing)
    state["task_id"] = task.id
    state["stage"] = "created"
    receipt.write_text(json.dumps(state, indent=2))
    task.set_script(repository="", working_dir=".", entry_point=entry.name, diff=source, binary="python")
    task.set_packages(["clearml==2.1.5"])
    base = "teacher2027-process-gate-" + producer_id
    task.set_base_docker(docker_image=IMAGE, docker_arguments=(
        f"--mount type=bind,src=/home/ai-admin/.clearml/cache/{base},dst=/clearml_agent_cache/{base},readonly "
        "-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081 "
        "--mount type=bind,src=/home/ai-admin/.clearml/cache/rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c,dst=/teacher2027-original,readonly --mount type=bind,src=/home/ai-admin/.clearml/cache/rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c,dst=/clearml_agent_cache/rbf-teacher2027-production-ee2b5167a542488e91292b7c68c47b8c,readonly -e NVIDIA_DRIVER_CAPABILITIES=compute,utility"))
    task.output_uri = "http://10.100.34.118:8081"
    task.reload()
    assert task.data.script.diff == source and task.data.script.entry_point == entry.name
    assert task.data.to_dict()["container"]["image"] == IMAGE
    # The just-created task is our sole permitted new task. Recheck physical ownership.
    eligibility(own_id=task.id)
    state["stage"] = "enqueue_requested"
    receipt.write_text(json.dumps(state, indent=2))
    Task.enqueue(task, queue_id=QUEUE)
    task.reload()
    state.update(stage="submitted", status=str(task.status))
    receipt.write_text(json.dumps(state, indent=2))
    print(json.dumps({k: state[k] for k in ("task_id", "stage", "status", "queue", "entry_sha256")}), flush=True)


if __name__ == "__main__":
    main()
