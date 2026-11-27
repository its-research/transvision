"""Prepare a single diagnostic dispatch with a gate for either idle four-card group."""
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110/single-event-diagnostic-20261112")
EXPECTED_PACKAGE = "f287a442f6ef23a59066e87c87c9efb350adba26f9e9e5a7873937ac55172744"
EXPECTED_CONTRACT = "0aa250affdebdb97e56a055e468cb5ba47b9a2560b0341ef9df11c9fa55ad4fb"
GATE = """
def worker_gate(workers, now):
    own = {worker['id']: worker for worker in workers if worker['id'].startswith('ubuntu26-2:')}
    require(set(own) == EXPECTED, 'missing or unexpected physical worker view')
    for worker in own.values():
        when = datetime.datetime.fromisoformat(worker['last_activity_time'].replace('Z', '+00:00'))
        require(0 <= (now - when).total_seconds() < 120, 'stale physical worker evidence')
    whole = (EXPECTED - HALVES).pop()
    require(not own[whole].get('task'), 'preserve live jobs on overlapping physical GPUs')
    consumers = {worker['id'] for worker in workers if any(q['id'] == Q4 for q in worker.get('queues', []))}
    require(consumers == HALVES, 'four-card queue consumers differ')
    eligible = {worker_id for worker_id in HALVES if not own[worker_id].get('task')}
    require(bool(eligible), 'no idle four-card group')
    return eligible
"""


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def worker_gate_checks(gate, constants):
    halves, expected, queue = (constants[key] for key in ("HALVES", "EXPECTED", "Q4"))
    whole = (expected - halves).pop()
    now = datetime.datetime.now(datetime.timezone.utc)

    def workers(busy=()):
        return [
            dict(id=worker, task={"id": "existing"} if worker in busy else None,
                 last_activity_time=now.isoformat(), queues=[{"id": queue}] if worker in halves else [])
            for worker in sorted(expected)
        ]

    assert gate(workers(), now) == halves
    for busy in halves:
        assert gate(workers((busy,)), now) == halves - {busy}
    for unavailable in (tuple(halves), (whole,)):
        try:
            gate(workers(unavailable), now)
        except ValueError:
            continue
        raise AssertionError("occupied GPUs admitted")
    invalid = workers()
    invalid[0]["last_activity_time"] = (now - datetime.timedelta(seconds=121)).isoformat()
    try:
        gate(invalid, now)
    except ValueError:
        pass
    else:
        raise AssertionError("stale heartbeat admitted")
    return 6


def read_state():
    return json.loads((ROOT / "unit14-diagnostic-dispatch-controller.json").read_bytes())


def save_state(stage, **values):
    state = dict(at=datetime.datetime.now().astimezone().isoformat(), stage=stage, **values)
    target = ROOT / "unit14-diagnostic-dispatch-controller.json"
    pending = target.with_suffix(".pending")
    pending.write_text(json.dumps(state, indent=2) + "\n")
    pending.replace(target)


def prepare():
    ready = json.loads((ROOT / "single-event-release-readiness.json").read_bytes())
    assert ready["package"]["sha256"] == EXPECTED_PACKAGE and ready["contract"]["sha256"] == EXPECTED_CONTRACT
    original = ROOT / "release_single_event_once.py"
    assert sha(original.read_bytes()) == ready["helpers"][original.name]["sha256"]
    source = ast.parse(original.read_bytes())
    index = next(i for i, node in enumerate(source.body) if isinstance(node, ast.FunctionDef) and node.name == "worker_gate")
    old_gate = source.body[index]
    source.body[index] = ast.parse(GATE).body[0]
    path = ROOT / "release_unit14_single_idle_group_once.py"
    raw = (ast.unparse(source) + "\n").encode()
    reverse = ast.parse(raw)
    reverse.body[index] = old_gate
    assert ast.dump(reverse) == ast.dump(ast.parse(original.read_bytes()))
    sys.path.insert(0, str(ROOT))
    ns = {"__name__": "unit14_gate_test", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), ns)
    tested = worker_gate_checks(ns["worker_gate"], ns)
    with path.open("xb") as stream:
        stream.write(raw)
    record = dict(dispatcher=path.name, dispatcher_SHA256=sha(raw),
                  package_SHA256=EXPECTED_PACKAGE, contract_SHA256=EXPECTED_CONTRACT,
                  worker_gate_checks=tested, other_dispatch_AST_unchanged=True, automatic_retry=False)
    with (ROOT / "unit14-idle-group-dispatch-validation.json").open("x") as stream:
        json.dump(record, stream, indent=2)
    return record


def wait_and_dispatch():
    from clearml.backend_api.session import Session

    validation = json.loads((ROOT / "unit14-idle-group-dispatch-validation.json").read_bytes())
    path = ROOT / validation["dispatcher"]
    raw = path.read_bytes()
    assert sha(raw) == validation["dispatcher_SHA256"]
    sys.path.insert(0, str(ROOT))
    ns = {"__name__": "unit14_wait_only", "__file__": str(path)}
    exec(compile(raw, str(path), "exec"), ns)
    with (ROOT / "unit14-diagnostic-controller.once.json").open("x") as stream:
        json.dump(dict(pid=os.getpid(), dispatcher_SHA256=sha(raw)), stream)
    session = Session()

    def api(service, method, body):
        response = session.send_request(service, method, json=body)
        response.raise_for_status()
        result = response.json()
        assert result["meta"]["result_code"] == 200
        return result["data"]

    try:
        while True:
            assert not (ROOT / "single-event-dispatch-once.json").exists()
            try:
                workers = api("workers", "get_all", {})["workers"]
                eligible = ns["worker_gate"](workers, datetime.datetime.now(datetime.timezone.utc))
                for queue in (ns["Q4"], ns["Q8"]):
                    if api("queues", "get_by_id", {"queue": queue})["queue"].get("entries"):
                        raise ValueError("preserve queued work")
            except ValueError as error:
                save_state("waiting_for_idle_four_card_group", reason=str(error))
                time.sleep(60)
                continue
            save_state("dispatching", eligible=sorted(eligible))
            subprocess.run([sys.executable, "-B", str(path), "dispatch", "--explicit-single-event-grant"], check=True)
            submission = json.loads((ROOT / "single-event-dispatch-once.json").read_bytes())
            save_state("submitted", task_id=submission["task_id"])
            return
    except BaseException as error:
        save_state("needs_attention", reason=type(error).__name__)
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["wait"]:
        wait_and_dispatch()
    else:
        assert len(sys.argv) == 1
        print(json.dumps(prepare()))
