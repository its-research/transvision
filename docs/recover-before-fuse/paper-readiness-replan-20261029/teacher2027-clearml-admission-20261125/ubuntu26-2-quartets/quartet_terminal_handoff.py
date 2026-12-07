"""Operator-side one-shot handoff. Only Linux computes the file digests."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from clearml import Task
from dispatch_preflight import get, IMAGE, PROJECT
from launch_pair import save

ROOT = Path(__file__).resolve().parent
JOURNAL = ROOT / "quartet-terminal-linux-submission.json"
RESULT = ROOT / "quartet-terminal-linux-result.json"
SOURCE = "6d85e7a9b9b5432aad6ecb5befb9b770"
NAME = "teacher2027 quartet terminal remote SHA readback once 20261128"
ENTRY = "readback_quartet_terminal_linux.py"
QUEUE = "5a84454c072349069e7b61af38637c6d"
WHOLE = "e02ffdb014bd40469d9df9d24d5c0138"
PREFIX = "10.100.34.130-5090:gpu"
GROUPS = {PREFIX + suffix for suffix in ("0,1,2,3", "4,5,6,7")}
ALL = GROUPS | {PREFIX + "0,1,2,3,4,5,6,7"}


def resources_free():
    workers = get("workers", "get_all", {})["workers"]
    visible = [w for w in workers if w["id"] in ALL]
    now = datetime.now(timezone.utc)
    if {w["id"] for w in visible} != ALL or len(visible) != len(ALL):
        return False
    if any(w.get("task") or not 0 <= (now-datetime.fromisoformat(w["last_report_time"])).total_seconds() <= 120
           for w in visible):
        return False
    listeners = {w["id"] for w in workers if any(q["id"] == QUEUE for q in w["queues"])}
    queues = get("queues", "get_all", {"id": [QUEUE, WHOLE]})["queues"]
    return listeners == GROUPS and {q["id"] for q in queues} == {QUEUE, WHOLE} and all(not q.get("entries") for q in queues)


def publish():
    script = (ROOT / ENTRY).read_bytes()
    assert len(script) == 4834
    assert not get("tasks", "get_all", {"name": "^"+NAME+"$", "only_fields": ["id"]})["tasks"]
    state = dict(state="create_requested", source_task=SOURCE, automatic_retry=False)
    save(JOURNAL,state,initial=True)
    task = Task.create(project_name=PROJECT, task_name=NAME, task_type=Task.TaskTypes.testing)
    state.update(state="created", task=task.id)
    save(JOURNAL,state)
    task.set_script(repository="", working_dir=".", entry_point=ENTRY, diff=script.decode(), binary="python")
    task.set_packages(["clearml==2.1.5", "requests"])
    task.set_base_docker(docker_image=IMAGE, docker_arguments="-e CLEARML_AGENT_FORCE_TASK_INIT=0 -e CLEARML_FILES_HOST=http://10.100.34.118:8081")
    task.reload()
    assert str(task.status) == "created" and task.data.script.diff.encode() == script
    assert task.data.script.entry_point == ENTRY and task.data.to_dict()["container"]["image"] == IMAGE
    state.update(state="waiting_for_source_terminal", bytes=len(script), source_byte_readback=True)
    save(JOURNAL,state)
    print(json.dumps(state),flush=True)
    return task,state


def run():
    task,state = publish()
    source = Task.get_task(task_id=SOURCE)
    while True:
        source.reload()
        status = str(source.status)
        if status == "completed":
            assert "quartet-comparison" in source.artifacts
            if resources_free():
                break
        elif status not in ("in_progress", "queued"):
            state.update(state="source_ended_without_verified_completion", source_status=status)
            save(JOURNAL,state)
            return
        time.sleep(45)
    task.reload()
    assert str(task.status) == "created" and task.data.script.diff.encode() == (ROOT/ENTRY).read_bytes()
    state.update(state="enqueue_requested", queue=QUEUE)
    save(JOURNAL,state)
    Task.enqueue(task,queue_id=QUEUE)
    state.update(state="submitted")
    save(JOURNAL,state)
    while True:
        task.reload()
        status = str(task.status)
        if status not in ("in_progress", "queued", "created"):
            break
        time.sleep(20)
    lines = [line for msg in task.get_reported_console_output(number_of_reports=500)
             for line in msg.splitlines() if line.startswith("{")]
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row,dict) and any(k in row for k in ("readback_key","measurements","reports_equal")):
            rows.append(row)
    ok = (status == "completed" and task.data.last_worker in GROUPS
          and any(r.get("source") == SOURCE and r.get("reports_equal") is True and r.get("files_verified") == 36 for r in rows)
          and {r["variant"] for r in rows if "measurements" in r} == {"baseline","optimized"}
          and len({r["readback_key"] for r in rows if "readback_key" in r}) == 36)
    save(RESULT,dict(source=SOURCE,task=task.id,worker=task.data.last_worker,status=status,verified=ok,rows=rows),initial=True)
    state.update(state="terminal", status=status, verified=ok)
    save(JOURNAL,state)
    print(json.dumps(state),flush=True)


if __name__ == "__main__":
    run()
