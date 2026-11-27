"""Render a pinned entry, or enqueue a unique explicit intent through ClearML."""
import argparse
import ast
import datetime
import fcntl
import json
import os
from pathlib import Path
import re

import entry
from clearml import Task
from clearml.backend_api.session import Session

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
QUEUE = "9350f33af13a448da8339eb7bea52fdf"
OVERLAP = "b4848a934ecc4aa6b48a80e6fc8ec602"
ORIGINAL_SOURCE = WORK.parent / "recovered-probe-sources" / "run_0010_action_crash_diagnostic_prepared.py"
ORIGINAL_SHA = "0f1b99cd43b86778833dde01c795091245b569e9979298ce06cf8ad505aafc12"
STAGE_RECEIPT_SHA = "dab8604c0128b5a3ecd091d11a0ee3d31a3d2626ea6a37703c1895506167ad70"


def script_for(binding):
    history = ORIGINAL_SOURCE.read_bytes()
    entry.require(entry.digest(history) == ORIGINAL_SHA, "historical diagnostic source changed")
    matches = [ast.literal_eval(node.value) for node in ast.parse(history).body if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "ORACLE" for t in node.targets)]
    entry.require(len(matches) == 1 and entry.digest(matches[0].encode()) == entry.ORACLE_SHA, "wrong frozen diagnostic")
    source = (HERE / "entry.py").read_text()
    for key, value in [("BINDING", binding), ("ORACLE", matches[0])]:
        placeholder = "\n" + key + " = None\n"
        entry.require(source.count(placeholder) == 1, "missing template placeholder")
        source = source.replace(placeholder, "\n" + key + " = " + repr(value) + "\n")
    compile(source, "action_supervisor.py", "exec")
    return source


def get(service, action, params):
    resp = Session().send_request(service=service, action=action, json=params, method="post", async_enable=False)
    resp.raise_for_status()
    obj = resp.json()
    entry.require(obj["meta"]["result_code"] == 200, "ClearML API response failed")
    return obj["data"]


def check_idle(title, own_task=None):
    workers = get("workers", "get_all", {})["workers"]
    selected = [w for w in workers if w["id"] == entry.WORKER]
    entry.require(len(selected) == 1 and not selected[0].get("task") and
                  QUEUE in [q["id"] for q in selected[0]["queues"]], "target worker unavailable")
    t = datetime.datetime.fromisoformat(selected[0]["last_report_time"])
    age = (datetime.datetime.now(datetime.timezone.utc) - t).total_seconds()
    entry.require(0 <= age <= 120, "stale worker report")
    for w in workers:
        if w["id"].startswith("10.100.34.18-A100:") and w.get("task"):
            gpus = re.fullmatch("10[.]100[.]34[.]18-A100:gpu([0-9,]+)", w["id"])
            entry.require(gpus is not None and set(gpus.group(1).split(",")).isdisjoint({"4", "5", "6", "7"}),
                          "overlapping A100 work")
    queues = get("queues", "get_all", {"id": [QUEUE, OVERLAP]})["queues"]
    entry.require({q["id"] for q in queues} == {QUEUE, OVERLAP} and all(not q.get("entries") for q in queues),
                  "another queued task has priority")
    competing = [w["id"] for w in workers if w["id"] != entry.WORKER and not w.get("task")
                 and any(q["id"] == QUEUE for q in w.get("queues", []))]
    entry.require(not competing, f"other idle workers subscribe to the shared queue: {competing}")
    check_unique(title, own_task)


def check_unique(title, own_task=None):
    exact = get("tasks", "get_all", {"name": "^" + re.escape(title) + "$", "page_size": 100,
                                     "only_fields": ["id", "name", "status"]})["tasks"]
    entry.require(all(t["id"] == own_task for t in exact), f"intent already has a registered task: {exact}")
    active = get("tasks", "get_all", {"name": "teacher2027", "status": ["created", "queued", "in_progress"],
                                      "page_size": 100, "only_fields": ["id", "name", "status"]})["tasks"]
    entry.require(all(t["id"] == own_task for t in active), f"teacher2027 task already active: {active}")


def update(path, state):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as stream:
        json.dump(state, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intent", required=True)
    parser.add_argument("--gate-source-dir", type=Path, default=WORK / "split-gate")
    parser.add_argument("--producer-id", required=True)
    parser.add_argument("--producer-receipt-sha", required=True)
    parser.add_argument("--reader-id", required=True)
    parser.add_argument("--reader-entry-sha", required=True)
    parser.add_argument("--reader-receipt-sha", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--enqueue", action="store_true")
    mode.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    title = entry.name(args.intent)
    bind = dict(intent=args.intent, producer_id=args.producer_id,
                producer_entry_sha256=entry.file_sha(args.gate_source_dir / "probe.py"),
                producer_receipt_sha256=args.producer_receipt_sha, reader_id=args.reader_id,
                reader_entry_sha256=args.reader_entry_sha, reader_receipt_sha256=args.reader_receipt_sha,
                stage_receipt_sha256=STAGE_RECEIPT_SHA, prep_sha256=entry.file_sha(args.gate_source_dir / "prep.py"),
                filter_sha256=entry.file_sha(args.gate_source_dir / "restrict_child.py"))
    entry.require(all(re.fullmatch("[0-9a-f]{64}", v) for k, v in bind.items() if k.endswith("sha256"))
                  and all(re.fullmatch("[0-9a-f]{32}", bind[k]) for k in ("producer_id", "reader_id")), "invalid bindings")
    source = script_for(bind)
    entry.prerequisites(bind)
    receipt = HERE / ("intent-" + args.intent + ".json")
    if not (args.enqueue or args.register_only):
        print(json.dumps({"validated": True, "entry_sha256": entry.digest(source.encode()), "binding": bind}))
        return
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        register_or_enqueue(args, receipt, title, bind, source)


def register_or_enqueue(args, receipt, title, bind, source):
    if receipt.exists():
        state = json.loads(receipt.read_bytes())
        entry.require(state["binding"] == bind and state["entry_sha256"] == entry.digest(source.encode()), "intent mismatch")
        if state["stage"] != "registered":
            print(receipt.read_text())
            return
        task = Task.get_task(task_id=state["task_id"])
    else:
        check_unique(title)
        state = {"title": title, "binding": bind, "entry_sha256": entry.digest(source.encode()),
                 "queue": QUEUE, "stage": "create_requested", "task_id": None, "automatic_retry": False}
        # A failed create or ambiguous enqueue leaves the intent locked for manual reconciliation.
        entry.dump(receipt, state)
        task = Task.create(project_name=entry.PROJECT, task_name=title, task_type=Task.TaskTypes.data_processing)
        state.update(task_id=task.id, stage="created")
        update(receipt, state)
        task.set_script(repository="", working_dir=".", entry_point="action_supervisor.py", diff=source, binary="python")
        task.set_packages(["clearml==2.1.5"])
        task.set_base_docker(docker_image=entry.IMAGE, docker_arguments=entry.arguments())
        task.output_uri = "http://10.100.34.118:8081"
    task.reload()
    container = task.data.to_dict()["container"]
    entry.require(task.data.script.diff == source and task.data.script.entry_point == "action_supervisor.py"
                  and container["image"] == entry.IMAGE and container["arguments"] == entry.arguments(),
                  "registered ClearML script or container differs")
    entry.require(task.name == title and str(task.status) == "created", "registered task is no longer a draft")
    state.update(stage="registered")
    update(receipt, state)
    if args.register_only:
        print(json.dumps({"task_id": task.id, "stage": state["stage"]}))
        return
    check_idle(title, task.id)
    state.update(stage="enqueue_requested")
    update(receipt, state)
    Task.enqueue(task, queue_id=QUEUE)
    task.reload()
    state.update(stage="submitted", status=str(task.status))
    update(receipt, state)
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
