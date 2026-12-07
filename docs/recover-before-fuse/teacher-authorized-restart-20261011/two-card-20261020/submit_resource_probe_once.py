"""User-corrected CUDA-visible probe; completed original retained, no teacher dispatch."""
import ast
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import signal

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "resource_probe.py"
SOURCE_SHA = "54c7c0e77b9fe032e819af67c5d2bb0c2edbc1face66b038379c0d58737eec1b"
PARENT = "7d91e6f76fbe42afaf9f5b940ec20eac"
WORKER = "10.100.35.121-L40S:gpu0,1,2"
QUEUE = "8d0f8b54037249eeb0f1cc70cbfe73ab"
NAME = "teacher3407 two-L40 CUDA-visible resource admission 20261020"
RECORD = ROOT / "resource-probe-submission.json"


def main():
    signal.alarm(120)
    source = SOURCE.read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == SOURCE_SHA
    ast.parse(source)
    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()

    def resources():
        response = session.send_request("workers", "get_all", json={})
        response.raise_for_status()
        now = datetime.datetime.now(datetime.timezone.utc)
        observed = []
        for worker in response.json()["data"]["workers"]:
            if not worker["id"].startswith("10.100.35.121-L40S:gpu"):
                continue
            cards = set(map(int, worker["id"].split(":gpu")[1].split(",")))
            if not cards & {0, 1, 2, 3, 4, 5}:
                continue
            assert not worker.get("task"), "candidate physical cards overlap a live task"
            age = (now - datetime.datetime.fromisoformat(worker["last_activity_time"])).total_seconds()
            assert 0 <= age < 90, "stale overlapping worker"
            observed.append({"worker": worker["id"], "age_seconds": age})
        assert any(w["worker"] == WORKER for w in observed)
        response = session.send_request("queues", "get_all", json={"id": [QUEUE]})
        response.raise_for_status()
        queues = response.json()["data"]["queues"]
        assert len(queues) == 1 and queues[0]["id"] == QUEUE
        assert not queues[0].get("entries"), "preserve existing queue work; do not insert probe"
        return {"checked_at": now.isoformat(), "overlapping_workers": observed}

    with (ROOT / "CUDA-visible-probe-dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not RECORD.exists(), "existing attempt must be reconciled, never duplicated"
        capacity = resources()
        parent = Task.get_task(task_id=PARENT)
        assert str(parent.status) == "created"
        assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest() == (
            "c847e3bef79402d7f8cf755530091f3a25601e07e7295c910f8aaefab8c01359")
        assert not Task.get_tasks(project_name=parent.get_project_name(), task_name="^" + NAME + "$")
        state = {"authority": "Human: teacher3407 改为两卡运行; necessary CUDA-visible resource admission for two-L40 execution",
                 "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 "probe_source_sha256": SOURCE_SHA, "parent_teacher_task": PARENT,
                 "expected_worker": WORKER, "queue_id": QUEUE, "capacity": capacity,
                 "status": "clone_requested", "task_id": None,
                 "teacher_dispatched": False, "automatic_retry_allowed": False,
                 "scientific_acceptance": False}

        def save():
            RECORD.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")

        save()
        probe = Task.clone(source_task=parent, name=NAME)
        state.update(task_id=probe.id, status="created")
        save()
        script = parent.data.script.to_dict()
        script.update(repository="", entry_point="CUDA_visible_probe.py", working_dir=".", diff=source)
        response = session.send_request("tasks", "edit", json={"task": probe.id, "script": script})
        response.raise_for_status()
        assert response.json()["meta"]["result_code"] == 200
        probe.set_parameters({"General/resource_probe_only": True,
                              "General/source_sha256": SOURCE_SHA,
                              "General/expected_worker": WORKER})
        probe.set_tags(["authorized-once-readonly-resource-probe", "CUDA-visible-L40-sm89", "no-teacher-execution"])
        probe.reload()
        assert probe.data.script.diff == source
        assert probe.data.to_dict()["container"] == parent.data.to_dict()["container"]
        state["capacity"] = resources()
        state["status"] = "enqueue_requested"
        save()
        Task.enqueue(probe, queue_id=QUEUE)
        probe.reload()
        state["status"] = str(probe.status)
        save()
        print(json.dumps({"task_id": probe.id, "status": state["status"], "teacher_dispatched": False}))


if __name__ == "__main__":
    main()
