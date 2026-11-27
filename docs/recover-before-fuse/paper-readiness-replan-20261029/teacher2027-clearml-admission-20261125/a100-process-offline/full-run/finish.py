"""Independently read the terminal full checker. Publish the qualified index only on request."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from clearml import Task
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout
from advance import existing, registered_entry, save, scheduler, gate, wait_for_task
from build_final_entry import definition
from build_sequence_entry import ROOT
from sequence_workflow import BIND_TASK, BIND_ENTRY, SOURCE, HIST, artifact_identity, download

INDEX = ROOT.parent.parent / "teacher2027-qualified-index-46-of-46.json"


def pin(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def worker_wait_state(title, task_id=None):
    try:
        scheduler.check_idle(title, task_id)
    except ValueError as exc:
        reason = str(exc)
        if reason not in {"target worker unavailable", "stale worker report", "overlapping A100 work",
                          "another queued task has priority"} and not reason.startswith("other idle workers subscribe to the shared queue:"):
            raise
        return {"state": "waiting_for_worker", "reason": reason}
    return None


def checker(args, definition, script):
    title = definition["name"]
    path = args.journal / "final-checker-intent.json"
    remote = existing(title)
    state = read_json(path) if path.exists() else None
    if state:
        assert state["definition"] == definition and state.get("task_id") in (None,remote)
    if remote is None:
        if state:
            raise RuntimeError("Existing check intent has no matching ClearML task. Reconcile before another create.")
        if not args.enqueue_checker:
            return None, {"state":"final_checker_ready", "entry_sha256":definition["entry_sha256"]}
        waiting = worker_wait_state(title)
        if waiting:
            return None, waiting
        state={"definition":definition,"stage":"create_requested","task_id":None}
        save(path,state,new=True)
        task=Task.create(project_name=gate.PROJECT,task_name=title,task_type=Task.TaskTypes.data_processing)
        state.update(stage="created",task_id=task.id)
        save(path,state)
        task.set_script(repository="",working_dir=".",entry_point=definition["entry_point"],diff=script,binary="python")
        task.set_packages(["clearml==2.1.5"])
        task.set_base_docker(docker_image=definition["image"],docker_arguments=definition["arguments"])
        task.output_uri="http://10.100.34.118:8081"
        registered_entry(task,definition)
        state["stage"]="registered"
        save(path,state)
    else:
        task=Task.get_task(task_id=remote)
        registered_entry(task,definition)
    status=str(task.status)
    if status=="created" and args.enqueue_checker and state and state["stage"]=="registered":
        waiting = worker_wait_state(title, task.id)
        if waiting:
            return None, waiting
        state["stage"]="enqueue_requested"
        save(path,state)
        Task.enqueue(task,queue_id=definition["queue"])
        state["stage"]="submitted"
        save(path,state)
        task.reload()
        status=str(task.status)
    if status!="completed":
        return None,{"state":status, "task":task.id,"automatic_retry":False}
    assert task.data.last_worker==gate.WORKER
    return task,None


def read_final_artifact(task, key, destination, *, watch=False):
    """Retry interrupted reads of the same registered bytes, retaining earlier verified files."""
    registration = artifact_identity(task.artifacts[key])
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        part = Path(staging) / "download"
        interruptions = 0
        while True:
            try:
                task.reload()
                assert artifact_identity(task.artifacts[key]) == registration
                result = download(task, key, part, registration[2], 64 * 1024**2)
            except (Timeout, ConnectionError, ChunkedEncodingError):
                part.unlink(missing_ok=True)
                interruptions += 1
                if interruptions >= 3 and not watch:
                    raise
                time.sleep(2 ** interruptions if interruptions < 3 else 3600)
                continue
            assert (result["uri"], result["bytes"], result["sha256"]) == registration
            os.link(part, destination)
            return result


def check_terminal(args, task, spec, binding, mapping, dest):
    rows=json.loads(mapping)
    by_sid={row["sequence_id"]:row for row in rows}
    assert len(by_sid)==len(rows)==46 and len({row["reader_task_id"] for row in rows})==46
    expected_keys={sid+"-independent.json" for sid in by_sid} | {"summary.json","final-verification.json","final-checker-exit.json",
        "final-checker.stdout","final-checker.stderr","receipt-mapping"}
    assert set(task.artifacts)==expected_keys
    raw={}
    registrations={}
    for key in sorted(expected_keys):
        registrations[key]=read_final_artifact(task, key, dest / key, watch=args.watch_to_publication)
        raw[key]=(dest/key).read_bytes()
    assert raw["receipt-mapping"]==mapping
    exit_record=json.loads(raw["final-checker-exit.json"])
    assert type(exit_record["returncode"]) is int and exit_record["returncode"]==0
    final=json.loads(raw["final-verification.json"])
    check=json.loads(raw["final-checker.stdout"])
    summary=json.loads(raw["summary.json"])
    assert final["checker"]==check and type(final["actual_checker_exit"]) is int and final["actual_checker_exit"]==0
    assert final["checker_sha256"]=="61f5cd19f71a225c6c8e54ca51874f41b3354d1fc1c07285d8a25f237045c047"
    assert final["qualified_index_updated"] is False and check["sequence_reports"]==46
    assert check["prerequisite_evidence_sha256"]==binding["prerequisite_sha256"]
    assert check["summary_sha256"]==registrations["summary.json"]["sha256"]
    assert summary["production_task"]==SOURCE and summary["production_recipe_sha256"]=="c0fa98c8f4ddeaf9581cbc5404ad6422335136331999ee0e856b3ec8621e77d9"
    assert summary["all_sequence_oracles_passed"] is True and summary["events"]==check["events"]==7445
    assert summary["factor_rows"]==check["factor_rows"]==225177 and summary["labels"]==check["labels"]>0
    handoff_path = ROOT / "final-oracle-handoff.json"
    assert pin(handoff_path.read_bytes())==HIST
    hist=read_json(handoff_path)["readback_files_sha256"]
    assert summary["readback_summary_sha256"]==hist["summary.json"] and summary["producer_receipt_sha256"]==hist["receipt.json"]
    assert summary["source_manifest_sha256"]==hist["exclusive-source-manifest.json"]
    assert summary["readback_rank_sha256"]==[hist[f"replay-rank{i}.json"] for i in range(4)]
    original={}
    for i in range(4):
        name=f"replay-rank{i}.json"
        rank_path=ROOT.parent.parent / "a100-native-readback/verified" / name
        rank_bytes=rank_path.read_bytes()
        assert pin(rank_bytes)==hist[name]
        rank=json.loads(rank_bytes)
        assert original.keys().isdisjoint(rank)
        original.update(rank)
    assert by_sid.keys()==original.keys()
    producer_receipt=(ROOT.parent.parent / "live-20261125T094220Z/receipt.json").read_bytes()
    assert pin(producer_receipt)==hist["receipt.json"]
    original_counts={s["sequence_id"]:(s["expected_events"],s["factor_parity"]["expected_rows"])
                     for rank in json.loads(producer_receipt)["ranks"] for s in rank["sequences"]}
    assert original_counts.keys()==original.keys()
    receipts={row["sequence_id"]:row for row in final["receipts"]}
    assert receipts.keys()==by_sid.keys() and len(final["receipts"])==46
    assert [r["sequence_id"] for r in summary["sequence_reports"]]==sorted(by_sid)
    accepted=[]
    for seq in summary["sequence_reports"]:
        sid=seq["sequence_id"]
        key=sid+"-independent.json"
        report=json.loads(raw[key]); mapping_row=by_sid[sid]; receipt=receipts[sid]
        assert report["sequence_id"]==sid and registrations[key]["sha256"]==seq["sha256"]==receipt["numeric_report_sha256"]
        assert receipt["ack_sha256"]==mapping_row["ack_sha256"] and receipt["reader_task_id"]==mapping_row["reader_task_id"]
        assert receipt["producer_task_id"]==mapping_row["producer_task_id"]
        stages=report["independent_report"]
        assert stages["targets"]["events"]==seq["events"] and report["factor_report"]["rows"]==seq["factors"]
        assert (seq["events"],seq["factors"])==original_counts[sid]
        assert report["native_database_sha256"]==original[sid]["sequence-0.sqlite"]["sha256"]
        assert report["native_database_sha256"]==report["collected_database_sha256"]==stages["database_sha256"]
        accepted.append(dict(seq,**{"numerical_task":receipt["producer_task_id"],"reader_task":receipt["reader_task_id"],
            "registered_ack_sha256":receipt["ack_sha256"], "native_database_sha256":report["native_database_sha256"]}))
    registered_entry(task,spec)
    assert str(task.status)=="completed" and set(task.artifacts)==expected_keys
    for key,reg in registrations.items():
        current=task.artifacts[key]
        assert (current.url,current.size,current.hash)==(reg["uri"],reg["bytes"],reg["sha256"])
    return {"kind":"teacher2027_single_producer_qualified_index_v1","seed":2027,
            "producer":SOURCE,"native_readback_task":binding["native_readback_task"],"binding_task":BIND_TASK,
            "frozen_final_oracle_handoff_sha256":HIST,"production_recipe_SHA256":summary["production_recipe_sha256"],
            "full_scoped_qualified_sequences":46,"full_scoped_qualified_sequence_ids":sorted(by_sid),
            "events":7445,"factor_rows":225177,"labels":summary["labels"],"final_checker_task":task.id,
            "final_checker_entry_sha256":spec["entry_sha256"],"frozen_checker_sha256":final["checker_sha256"],
            "final_checker_actual_exit":0,"final_checker_summary_sha256":check["summary_sha256"],
            "prerequisite_evidence_sha256":binding["prerequisite_sha256"],"registered_final_artifacts":registrations,
            "sequence_reports":accepted}


def finish_once(args):
    with (args.journal/".controller.lock").open("a+") as handle:
        lock_mode = fcntl.LOCK_EX if args.watch_to_publication else fcntl.LOCK_EX | fcntl.LOCK_NB
        fcntl.flock(handle.fileno(), lock_mode)
        mapping = (args.journal / "verified46.json").read_bytes()
        task=Task.get_task(task_id=BIND_TASK)
        binding_sha=task.artifacts["full-bindings"].hash
        binding,_=gate.registered(BIND_TASK,BIND_ENTRY,"full-bindings",binding_sha)
        assert binding["source_task"]==SOURCE and binding["handoff_sha256"]==HIST
        script,spec=definition(mapping,binding_sha)
        terminal,state=checker(args,spec,script)
        if state:
            return state
        with tempfile.TemporaryDirectory() as workspace:
            index=check_terminal(args,terminal,spec,binding,mapping,Path(workspace))
        if args.publish:
            if INDEX.exists():
                assert read_json(INDEX)==index,"Existing qualified index differs; preserve it and reconcile."
            else:
                # The hard link is exclusive and atomic. Only a complete, fsynced index obtains the final name.
                fd, name = tempfile.mkstemp(dir=INDEX.parent, prefix=".teacher2027-index-", suffix=".tmp")
                try:
                    with os.fdopen(fd,"wb") as f:
                        f.write(json.dumps(index,indent=2,allow_nan=False).encode()+b"\n")
                        f.flush()
                        os.fsync(f.fileno())
                    os.link(name,INDEX)
                    directory=os.open(INDEX.parent,os.O_RDONLY)
                    try:os.fsync(directory)
                    finally:os.close(directory)
                finally:
                    os.unlink(name)
        return {"full_readback_verified":True,"qualified_sequences":46,"task":terminal.id,
                "published":args.publish,"index":str(INDEX) if args.publish else None}


def watch_to_publication(args):
    # Only local files are consulted until the sequence controller has committed all 46 receipts.
    with (args.journal / ".final-watch.lock").open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = args.journal / "verified46.json"
        if not marker.is_file():
            print(json.dumps({"state": "waiting_for_46_verified_receipts"}), flush=True)
        while not marker.is_file():
            time.sleep(60)
        args.enqueue_checker = True
        args.publish = True
        while True:
            result = finish_once(args)
            print(json.dumps(result), flush=True)
            if result.get("published") is True:
                return
            if result["state"] in ("queued", "in_progress"):
                wait_for_task(result["task"], 3600)
            elif result["state"] == "waiting_for_worker":
                time.sleep(3600)
            else:
                raise RuntimeError(f"Final checker needs reconciliation: {result}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--journal",type=Path,required=True)
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--enqueue-checker",action="store_true")
    actions.add_argument("--publish",action="store_true")
    actions.add_argument("--watch-to-publication", action="store_true",
                         help="Wait for the existing sequence controller, then run and verify the final checker.")
    args=p.parse_args()
    if args.watch_to_publication:
        watch_to_publication(args)
    else:
        print(json.dumps(finish_once(args)))


if __name__=="__main__":
    main()
