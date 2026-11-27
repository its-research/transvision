"""Advance existing teacher2027 work through ClearML. Dispatch is explicitly opt-in."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

from clearml import Task
from requests.exceptions import ConnectionError, Timeout
from build_sequence_entry import render
import sequence_workflow as workflow

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "split-diagnostic-run"))
import dispatch as scheduler
import entry as gate


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def save(path, value, new=False):
    """Publish a crash-durable state before each non-idempotent ClearML call."""
    data = canonical(value) + b"\n"
    if new:
        target = path
    else:
        target = path.with_name(path.name + f".{os.getpid()}.tmp")
    with target.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if not new:
        os.replace(target, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def existing(title):
    rows = scheduler.get("tasks","get_all",{"name":"^" + re.escape(title) + "$","page_size":100,
                                         "only_fields":["id","name","status"]})["tasks"]
    if len(rows) > 1:
        raise RuntimeError("Duplicate registered tasks for " + title + ": " + str([r["id"] for r in rows]))
    return rows[0]["id"] if rows else None


def registered_entry(task, definition):
    task.reload()
    container = task.data.to_dict()["container"]
    assert task.name == definition["name"]
    assert gate.digest(task.data.script.diff.encode()) == definition["entry_sha256"]
    assert task.data.script.entry_point == definition["entry_point"]
    assert container["image"] == definition["image"] and container["arguments"] == definition["arguments"]


def stage(args, config):
    sid, mode = config["sid"], config["mode"]
    path = args.journal / (sid + "-" + mode + ".json")
    title = workflow.title(mode,sid)
    if path.exists():
        cached = json.loads(path.read_bytes())
        assert cached["config"] == config and cached["definition"]["name"] == title
        if cached.get("stage") == "completed":
            pin = cached["verified"]
            assert pin["task_id"] == cached["task_id"] and pin["entry_sha256"] == cached["definition"]["entry_sha256"]
            assert re.fullmatch("[0-9a-f]{64}", pin["receipt_sha256"])
            return pin, None
    remote_id = existing(title)
    if path.exists():
        state = json.loads(path.read_bytes())
        assert state["config"] == config and state["definition"]["name"] == title
        definition = state["definition"]
        if state.get("task_id") is not None and remote_id != state["task_id"]:
            raise RuntimeError("Stored task and ClearML disagree for " + title)
        if remote_id is None:
            # A create was attempted. Its eventual backend result is not known.
            return None, {"state":"reconcile_create","sequence":sid,"mode":mode,"intent":str(path)}
    else:
        source,definition = render(config)
        state = {"config":config,"definition":definition,"stage":"create_requested","task_id":None}
        if remote_id is None:
            if not args.enqueue:
                return None, {"state":"eligible","sequence":sid,"mode":mode,"expected_entry_sha":definition["entry_sha256"]}
            try:
                scheduler.check_idle(title)
            except ValueError as exc:
                return None, {"state":"waiting_for_worker","sequence":sid,"mode":mode,"reason":str(exc)}
            save(path,state,new=True)
            task = Task.create(project_name=gate.PROJECT,task_name=title,task_type=Task.TaskTypes.data_processing)
            state.update(stage="created",task_id=task.id)
            save(path,state)
            task.set_script(repository="", working_dir=".", entry_point=definition["entry_point"], diff=source,binary="python")
            task.set_packages(["clearml==2.1.5"])
            task.set_base_docker(docker_image=definition["image"], docker_arguments=definition["arguments"])
            task.output_uri="http://10.100.34.118:8081"
            registered_entry(task,definition)
            state["stage"]="registered"
            save(path,state)
            remote_id=task.id
        else:
            # Adopt only an exact source/image/argument match. A foreign task using this name blocks the intent.
            task = Task.get_task(task_id=remote_id)
            registered_entry(task,definition)
            state.update(stage="existing",task_id=remote_id)
            if args.enqueue:
                save(path,state,new=True)
    task = Task.get_task(task_id=remote_id)
    registered_entry(task,definition)
    if state.get("task_id") is None and args.enqueue:
        state.update(task_id=remote_id,stage="existing")
        save(path,state)
    status=str(task.status)
    if status=="created":
        if not args.enqueue or state["stage"] != "registered":
            return None, {"state":"created_pending_reconciliation","sequence":sid,"mode":mode,"task":task.id}
        try:
            scheduler.check_idle(title,task.id)
        except ValueError as exc:
            return None, {"state":"waiting_for_worker","sequence":sid,"mode":mode,"task":task.id,"reason":str(exc)}
        state["stage"]="enqueue_requested"
        save(path,state)
        Task.enqueue(task,queue_id=definition["queue"])
        state["stage"]="submitted"
        save(path,state)
        task.reload()
        status=str(task.status)
    if status in ("failed","stopped","closed","published"):
        raise RuntimeError(f"{sid} {mode} terminated with status {status}, task {task.id}")
    if status != "completed":
        return None, {"state":status,"sequence":sid,"mode":mode,"task":task.id}
    key = {"producer":"numeric-run.json","reader":"ack","cleanup":"cleanup"}[mode]
    artifact = task.artifacts[key]
    receipt, _ = gate.registered(task.id,definition["entry_sha256"],key,artifact.hash)
    if mode=="producer":
        assert receipt["task"]==task.id and receipt["sequence_id"]==sid and receipt["failure"] is None
        assert type(receipt["actual_exit"]) is int and receipt["actual_exit"]==0
        assert type(receipt["preparation_exit"]) is int and receipt["preparation_exit"]==0
        assert receipt["evidence_sha256"]==task.artifacts["sequence-evidence"].hash
    elif mode=="reader":
        assert receipt["reader_task_id"]==task.id and receipt["reader_entry_sha256"]==definition["entry_sha256"]
        assert receipt["sequence_id"]==sid and receipt["producer_task_id"]==config["producer"]["task_id"]
        assert type(receipt["reader_exit_code"]) is int and receipt["reader_exit_code"]==0
        assert all(receipt[k] is True for k in ("complete_eof","registered_sha256_verified","all_members_sha256_verified",
              "sequence_validation_passed","all_current_native_members_hashed","all_derived_payloads_independently_hashed"))
    else:
        assert receipt["task"]==task.id and receipt["sequence_id"]==sid and receipt["completed"] is True
        assert receipt["removed"]==["audit.jsonl","predictions.jsonl","sequence-00.sqlite"]
        assert receipt["producer_task_id"]==config["producer"]["task_id"] and receipt["reader_task_id"]==config["reader"]["task_id"]
        assert receipt["ack_sha256"]==config["reader"]["receipt_sha256"]
    pin={"task_id":task.id,"entry_sha256":definition["entry_sha256"],"receipt_sha256":artifact.hash}
    if args.enqueue and state.get("verified")!=pin:
        state.update(stage="completed",verified=pin)
        save(path,state)
    return pin,None


def prerequisites(args):
    if not args.action_intent.is_file():
        return None, {"state":"awaiting_diagnostic_intent","intent":str(args.action_intent)}
    action = json.loads(args.action_intent.read_bytes())
    if not action.get("task_id"):
        return None, {"state":"awaiting_diagnostic_registration","intent":str(args.action_intent)}
    ids=[(workflow.BIND_TASK,workflow.BIND_ENTRY,"full-bindings"),(action["task_id"],action["entry_sha256"],"action-diagnostic.json")]
    rows=[]
    for task_id,entry_sha,key in ids:
        assert re.fullmatch("[0-9a-f]{32}",task_id) and re.fullmatch("[0-9a-f]{64}",entry_sha)
        task=Task.get_task(task_id=task_id)
        task.reload()
        assert gate.digest(task.data.script.diff.encode())==entry_sha
        status=str(task.status)
        if status in ("failed","stopped","closed","published"):
            raise RuntimeError(f"Prerequisite {task_id} is {status}")
        if status!="completed":
            return None, {"state":"awaiting_prerequisite","task":task_id,"status":status}
        pin=task.artifacts[key].hash
        proof,_=gate.registered(task_id,entry_sha,key,pin)
        rows.append((pin,proof))
    (bind_sha,binding),(action_sha,diagnostic)=rows
    assert binding["task"]==workflow.BIND_TASK and binding["handoff_sha256"]==workflow.HIST
    assert binding["source_task"]==workflow.SOURCE and binding["numerical_started"] is False
    assert diagnostic["binding"]==action["binding"] and diagnostic["task_id"]==action["task_id"]
    assert diagnostic["sequence"]=="0010" and diagnostic["action_diagnostic_completed"] is True
    assert type(diagnostic["actual_exit"]) is int and diagnostic["actual_exit"]==0
    assert diagnostic["final_report"]["action"]["events"]==124 and diagnostic["diagnostic_oracle_sha256"]==gate.ORACLE_SHA
    gate.prerequisites(action["binding"])
    return {"bindings_sha256":bind_sha,"admission":action["binding"],
            "action":{"task_id":action["task_id"],"entry_sha256":action["entry_sha256"],"receipt_sha256":action_sha}},None


def advance(args):
    prep,state=prerequisites(args)
    if state:
        return state
    base={"bindings_sha256":prep["bindings_sha256"], "reserve_bytes":args.reserve_bytes,
          "evidence_limit_bytes":args.evidence_limit_bytes}
    ids=[]
    for i in range(4):
        rank=ROOT.parent.parent / "a100-native-readback/verified" / f"replay-rank{i}.json"
        exact=json.loads((ROOT / "final-oracle-handoff.json").read_bytes())["readback_files_sha256"]
        assert hashlib.sha256(rank.read_bytes()).hexdigest()==exact[rank.name]
        ids.extend(json.loads(rank.read_bytes()))
    assert len(set(ids))==len(ids)==46 and "0010" in ids
    order=["0010",*sorted(set(ids)-{"0010"})]
    previous=None
    mapping=[]
    for sid in order:
        producer=None
        reader=None
        for mode in ("producer","reader","cleanup"):
            config=dict(base,mode=mode,sid=sid)
            if mode=="producer":
                config.update(admission=prep["admission"],action=prep["action"],previous_cleanup=previous)
            elif mode=="reader":
                config["producer"]=producer
            else:
                config.update(producer=producer,reader=reader)
            result,state=stage(args,config)
            if state:
                state["verified_sequences"]=len(mapping)+(mode=="cleanup")
                return state
            if mode=="producer":
                producer=result
            elif mode=="reader":
                reader=result
            else:
                previous=result
        mapping.append({"sequence_id":sid,"producer_task_id":producer["task_id"],"producer_entry_sha256":producer["entry_sha256"],
                        "reader_task_id":reader["task_id"],"reader_entry_sha256":reader["entry_sha256"],
                        "ack_key":"ack","ack_sha256":reader["receipt_sha256"]})
    assert len(mapping)==46 and len({row["reader_task_id"] for row in mapping})==46
    target=args.journal / "verified46.json"
    if args.enqueue:
        if target.exists(): assert json.loads(target.read_bytes())==mapping
        else: save(target,mapping,new=True)
    return {"state":"all_sequence_receipts_verified","verified_sequences":46,
            "mapping":str(target) if target.exists() else None,
            "mapping_sha256":hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None,
            "frozen_final_checker_pending":True,"qualified_index_updated":False}


def wait_for_task(task_id, interval):
    """Poll just the existing task. The normal stage checks run again after it leaves the queue or worker."""
    while True:
        time.sleep(interval)
        try:
            found = scheduler.get("tasks", "get_all", {"id": [task_id], "only_fields": ["id", "status"]})["tasks"]
        except (Timeout, ConnectionError):
            print(json.dumps({"state": "status_read_unavailable", "task": task_id}), flush=True)
            continue
        if len(found) != 1 or found[0]["id"] != task_id:
            raise RuntimeError(f"ClearML cannot identify registered task {task_id}")
        if found[0]["status"] not in ("queued", "in_progress"):
            return


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action-intent",type=Path,required=True)
    parser.add_argument("--journal",type=Path,required=True)
    parser.add_argument("--reserve-bytes",type=int,default=1024**3)
    parser.add_argument("--evidence-limit-bytes",type=int,default=256*1024**2)
    parser.add_argument("--enqueue",action="store_true")
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--poll-seconds",type=int,default=3600)
    args=parser.parse_args()
    assert args.poll_seconds>0 and 64*1024**2<=args.reserve_bytes<=64*1024**3
    assert 0<args.evidence_limit_bytes<=1024**3
    args.journal.mkdir(parents=True,exist_ok=True)
    with (args.journal/".controller.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                result = advance(args)
            except (Timeout, ConnectionError) as error:
                request = error.request
                if not args.watch or request is None or request.method != "GET":
                    raise
                print(json.dumps({"state": "receipt_read_unavailable"}), flush=True)
                time.sleep(args.poll_seconds)
                continue
            print(json.dumps(result,ensure_ascii=False),flush=True)
            if not args.watch or result["state"] in ("all_sequence_receipts_verified","reconcile_create",
                    "created_pending_reconciliation","eligible"):
                return
            if result["state"] in ("queued", "in_progress"):
                wait_for_task(result["task"], args.poll_seconds)
            else:
                time.sleep(args.poll_seconds)


if __name__=="__main__":
    main()
