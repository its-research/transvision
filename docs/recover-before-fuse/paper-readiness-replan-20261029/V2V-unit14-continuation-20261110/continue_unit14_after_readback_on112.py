"""Continue the approved unit 14 run only after the event-272 readback passes."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from clearml import Task
from clearml.backend_api.session import Session

ROOT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110")
BASE = ROOT / "single-event-diagnostic-20261112"
PHYSICAL = ROOT / "physical-accounting-event272-candidate-20261112"
READBACK = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112/physical-event272-registered-readback")
RESUME = ROOT / "physical-accounting-resume273-20261113"
TASK = "f4b6209084384641bfa29216a8c63b2e"


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def state(stage, **values):
    target = PHYSICAL / "resume-controller-current.json"
    pending = target.with_suffix(".pending")
    pending.write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),
                                       stage=stage, **values), indent=2))
    pending.replace(target)


def pin(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(bytes=path.stat().st_size, sha256=digest)


def wait_readback():
    while True:
        task = Task.get_task(task_id=TASK)
        status = str(task.status)
        path = READBACK / "collection.json"
        if path.is_file():
            try:
                receipt = json.loads(path.read_bytes())
            except json.JSONDecodeError:
                time.sleep(5)
                continue
            assert status == "completed" and receipt["task_id"] == TASK and receipt["independent_readback_passed"]
            return
        if status in ("failed", "stopped", "closed"):
            raise RuntimeError("event 000272 did not complete successfully")
        if status == "completed":
            pid = int((PHYSICAL / "independent-collection-watch.pid").read_text())
            proc = Path(f"/proc/{pid}/stat")
            # Recheck the receipt after the collector exits to cover the
            # race between publishing the receipt and process termination.
            if not proc.exists() or proc.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                if not path.is_file():
                    raise RuntimeError("independent collector exited without a receipt")
                continue
        state("waiting_event272_readback", task_status=status)
        time.sleep(30)


def prepare():
    with (PHYSICAL / "unit14_resume_remaining_events.py").open("rb") as source:
        subprocess.run([sys.executable, "-B", str(PHYSICAL / "prepare_unit14_resume_on112.py")],
                       stdin=source, check=True)
    old = BASE / "release_unit14_single_idle_group_once.py"
    assert pin(old)["sha256"] == "f8a48a07063b86d70455d4d3396697b4af737e57378be449aad56f761de9da24"
    text = old.read_text()
    text = text.replace("single failed transaction diagnostic source publication once 20261029",
                        "physical accounting resume273 source publication 20261113")
    text = text.replace("original failed transaction272 capacity observation once 20261029",
                        "physical accounting resume events273-309 once 20261113")
    dispatcher = RESUME / "release_resume_once.py"
    compile(text, str(dispatcher), "exec")
    with dispatcher.open("x") as stream:
        stream.write(text)
    ready = json.loads((RESUME / "candidate-readiness.json").read_bytes())
    assert ready["resume_from"] == 273 and ready["expected_events"] == 310
    ready["helpers"] = {name: pin(RESUME / name) for name in (
        dispatcher.name, "single-event-remote-loader.py", "single_event_common.py",
    )}
    write(RESUME / "single-event-release-readiness.json", ready)
    grant = dict(
        human_approved=True, human_response="通过后继续用空闲四卡完成剩余事件，跟进到单元14独立验收和来源汇合，更新总覆盖索引。",
        unit_index=14, event_ordinal=272, resume_from_ordinal=273, maximum_event_calls=37,
        automatic_retry=False, contract_sha256=ready["contract"]["sha256"],
        package_sha256=ready["package"]["sha256"], package_bytes=ready["package"]["bytes"],
        destination="http://10.100.34.118:8081", publication_once=True, execution_once=True,
        accounting_policy="materialized_prefix_records_v1",
    )
    write(RESUME / "single-event-specific-authorization.json", grant)
    return dispatcher


def wait_resources(dispatcher):
    sys.path.insert(0, str(RESUME))
    ns = {"__name__": "resource_check", "__file__": str(dispatcher)}
    exec(compile(dispatcher.read_bytes(), str(dispatcher), "exec"), ns)
    session = Session()

    def api(service, method, body):
        response = session.send_request(service, method, json=body)
        response.raise_for_status()
        result = response.json()
        assert result["meta"]["result_code"] == 200
        return result["data"]

    while True:
        try:
            workers = api("workers", "get_all", {})["workers"]
            eligible = ns["worker_gate"](workers, datetime.datetime.now(datetime.timezone.utc))
            for queue in (ns["Q4"], ns["Q8"]):
                if api("queues", "get_by_id", {"queue": queue})["queue"].get("entries"):
                    raise ValueError("queue has pending work")
        except ValueError as error:
            state("waiting_idle_four_cards", reason=str(error))
            time.sleep(60)
        else:
            state("dispatching", eligible=sorted(eligible))
            return


def main():
    wait_readback()
    state("preparing_remaining_events")
    dispatcher = prepare()
    subprocess.run([sys.executable, "-B", str(dispatcher), "publish", "--explicit-single-event-grant"], check=True)
    wait_resources(dispatcher)
    subprocess.run([sys.executable, "-B", str(dispatcher), "dispatch", "--explicit-single-event-grant"], check=True)
    receipt = json.loads((RESUME / "single-event-dispatch-once.json").read_bytes())
    state("remaining_events_submitted", task_id=receipt["task_id"])


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        state("needs_attention", error_type=type(error).__name__, reason=str(error))
        raise
