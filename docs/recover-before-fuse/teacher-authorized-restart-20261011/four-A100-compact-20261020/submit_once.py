"""Dispatch the explicitly authorized four-A100 compact teacher once."""
import ast
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import signal

ROOT = Path(__file__).resolve().parent
PARENT = "7d91e6f76fbe42afaf9f5b940ec20eac"
PREDECESSOR = "da292c8e4a084b689f8b1daedbc42cbd"
LIVE_REPLAY = "03225babc6c34e45b56f202190ddfcb0"
WORKER = "10.100.34.18-A100:gpu0,1,2,3"
QUEUE = "9350f33af13a448da8339eb7bea52fdf"
NAME = "teacher3407 four-A100 compact witnesses sequence-verified storage 20261020"
UUIDS = [
    "GPU-34b2e1f1-f1e9-9b47-b959-25a229ad3f8c",
    "GPU-61cda1ee-cb79-9c9c-16fe-8e77bc60c51f",
    "GPU-805b5ff4-452d-24ef-5ceb-cf0531a9e6dc",
    "GPU-1127a71f-f719-b690-0ba8-964a5aae51a1",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def main():
    signal.alarm(120)
    source_path = ROOT / "teacher3407-four-A100-compact-candidate.py"
    source = source_path.read_text()
    ast.parse(source)
    plan = json.loads((ROOT / "plan-candidate.json").read_text())
    assert digest(source_path) == plan["bootstrap_sha256"]
    controls = json.loads((ROOT / "live-compact-oracle-check.json").read_text())
    assert controls["passed"] and len(controls["cases"]) == 6
    assert controls["producer_sha256"] == plan["bootstrap_sha256"]
    for file in ("storage-regression-check.json", "sequence-storage-check.json", "collection-check.json"):
        assert json.loads((ROOT / file).read_text())["passed"]
    assert json.loads((ROOT / "collection-check.json").read_text())["collector_sha256"] == digest(ROOT / "collect_sequences.py")
    assert json.loads((ROOT / "sequence-storage-check.json").read_text())["source_sha256"] == digest(ROOT / "sequence_storage.py")
    big = json.loads((ROOT / "large-witness-check.json").read_text())
    assert big["writer_and_independent_reader_exact"] and big["actual_raw_bytes"] > 256 * 1024**2
    assert big["codec_sha256"] == plan["exclusive_patches"]["transvision/models/event_track_v2x/compact_witness_storage.py"]
    plan.update(admitted_GPU_UUIDs=UUIDS, compact_storage_software_controls_passed=True)

    from clearml import Task
    from clearml.backend_api.session import Session
    session = Session()

    def resources():
        response = session.send_request("workers", "get_all", json={})
        response.raise_for_status()
        workers = response.json()["data"]["workers"]
        now = datetime.datetime.now(datetime.timezone.utc)
        observed = []
        replay_found = False
        for worker in workers:
            if not worker["id"].startswith("10.100.34.18-A100:gpu"):
                continue
            cards = set(map(int, worker["id"].split(":gpu")[1].split(",")))
            age = (now - datetime.datetime.fromisoformat(worker["last_activity_time"])).total_seconds()
            if cards & {0, 1, 2, 3}:
                assert not worker.get("task"), "candidate physical cards overlap an active task"
                assert 0 <= age < 90, "overlapping worker observation stale"
                observed.append({"worker": worker["id"], "age_seconds": age, "task": worker.get("task")})
            if worker["id"] == "10.100.34.18-A100:gpu4,5,6,7":
                replay_found = worker.get("task", {}).get("id") == LIVE_REPLAY and 0 <= age < 90
        assert any(w["worker"] == WORKER for w in observed)
        # Both workers share GPU4-A100. Confirm the other remains occupied so
        # this new task cannot intentionally be dispatched onto the live replay.
        assert replay_found, "reconcile shared queue worker availability before any enqueue"
        response = session.send_request("queues", "get_all", json={"id": [QUEUE]})
        response.raise_for_status()
        queues = response.json()["data"]["queues"]
        assert len(queues) == 1 and not queues[0].get("entries"), "preserve existing queue work"
        return {"checked_at": now.isoformat(), "overlapping_workers": observed,
                "disjoint_replay_binding_confirmed": True,
                "actual_GPU_UUID_occupancy_and_disk_rechecked_inside_candidate": True}

    record_path = ROOT / "submission.json"
    with (ROOT / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not record_path.exists(), "reconcile existing attempt, never duplicate"
        capacity = resources()
        parent = Task.get_task(task_id=PARENT)
        assert str(parent.status) == "created"
        assert digest(ROOT.parent / "teacher-original-producer-readback-20261020.py") == hashlib.sha256(parent.data.script.diff.encode()).hexdigest()
        original_plan = json.loads(parent.get_parameters()["General/plan"])
        expected = json.loads((ROOT.parent / "two-card-20261020/original-plan-readback.json").read_text())
        assert original_plan == expected
        assert str(Task.get_task(task_id=PREDECESSOR).status) == "completed"
        assert not Task.get_tasks(project_name=parent.get_project_name(), task_name="^" + NAME + "$")
        state = {
            "authority": ["查看为什么teacher3407需要那么多存储空间，进行优化",
                          "存储优化后的版本在A100上进行", "四卡", "不禁用cuda"],
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "parent_task_preserved": PARENT, "task_id": None, "status": "clone_requested",
            "source_sha256": plan["bootstrap_sha256"], "plan": plan,
            "queue_id": QUEUE, "expected_worker": WORKER, "capacity": capacity,
            "scientific_acceptance": False, "automatic_retry_allowed": False,
            "software_controls": {name: digest(ROOT / name) for name in
                                  ("live-compact-oracle-check.json", "large-witness-check.json",
                                   "sequence-storage-check.json", "collection-check.json")},
            "storage_admission": "Actual runtime must pass >=454501766510 free bytes before and after all input preparation; empirical headroom, not a seed3407 bound",
        }

        def save():
            record_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")

        save()
        task = Task.clone(source_task=parent, name=NAME)
        state.update(task_id=task.id, status="created")
        save()
        script = parent.data.script.to_dict()
        script.update(repository="", entry_point="teacher3407_compact_four_A100.py", working_dir=".", diff=source)
        response = session.send_request("tasks", "edit", json={"task": task.id, "script": script})
        response.raise_for_status()
        assert response.json()["meta"]["result_code"] == 200
        parameters = parent.get_parameters()
        parameters.update({"General/plan": canonical(plan),
                           "General/recipe_sha256": hashlib.sha256(canonical(plan).encode()).hexdigest()})
        task.set_parameters(parameters)
        task.set_tags(["authorized-four-A100-teacher3407", "compact-witness-v2",
                       "per-sequence-full-byte-preservation", "independent-acceptance-pending"])
        task.reload()
        assert task.data.script.diff == source
        assert task.data.to_dict()["container"] == parent.data.to_dict()["container"]
        assert json.loads(task.get_parameters()["General/plan"]) == plan
        state["capacity"] = resources()
        state["status"] = "enqueue_requested"
        save()
        Task.enqueue(task, queue_id=QUEUE)
        task.reload()
        state.update(status=str(task.status), enqueued_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        save()
        print(json.dumps({"task_id": task.id, "status": state["status"], "queue": QUEUE,
                          "expected_worker": WORKER, "scientific_acceptance": False}))


if __name__ == "__main__":
    main()
