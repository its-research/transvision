"""Observe the original unit9 attempt; dispatch independent checks once on success.

This lightweight SSH112 controller never runs model or oracle computation. It
does not retry failed scientific tasks or change existing worker allocation.
"""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

R = Path("/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109")
PRODUCER = "d3a1c0f3992548e28ec09dca460e069d"
PRODUCTION_SHA = "301ba9b11546f92eadcda9cfed4670a204789c3b305a32f0ecdd1a4c6abaa9dd"
INDEPENDENT_SHA = "b110ade9d7460cdda2f02be35b740d3dade7b8561727dcd0a8587b492da9537c"
DISPATCH_SHA = "bd645ab14faface2f2700c314733a5f267ad32cd3b94e98b27a279645202c2af"
DISPATCH = R / "dispatch_unit9_scientific_stages_prepared_20261110.py"
GRANT = R / "unit9-human-scientific-grant-20261110.json"
STATE = R / "unit9-chain-controller-current.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fresh_state(**values):
    record = dict(at=datetime.datetime.now().astimezone().isoformat(), producer_task_id=PRODUCER, unit_index=9, events=147, factor_rows=12189, automatic_retry=False, qualified_coverage_not_changed_by_controller=True, **values)
    pending = STATE.with_suffix(".pending")
    pending.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    pending.replace(STATE)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def artifact_snapshot(task):
    return {name: dict(bytes=asset.size, sha256=asset.hash, url=asset.url) for name, asset in task.artifacts.items()}


def collect_registered(task):
    """Verify registered small evidence; leave the formal coverage join separate."""
    import requests
    from clearml.backend_api.session import Session

    assert str(task.status) == "completed"
    assert digest(task.data.script.diff.encode()) == INDEPENDENT_SHA
    refs = artifact_snapshot(task)
    required = {
        "unit9-independent-terminal",
        "unit9-native-full-SHA-inventory",
        "unit9-unit9-complete.json",
        "unit9-collection--independent-output-prefilter--unit9-six-checks-terminal-full-readback.json",
    }
    assert required <= refs.keys()
    output = R / "unit9-independent-registered-readback-once"
    output.mkdir()
    saved = {}
    for name, ref in sorted(refs.items()):
        assert Path(name).name == name and name not in (".", "..")
        assert ref["url"].startswith("http://10.100.34.118:8081/")
        path = output / name
        h = hashlib.sha256()
        count = 0
        with requests.get(ref["url"], headers=Session().add_auth_headers({"Accept-Encoding": "identity"}), stream=True, allow_redirects=False, timeout=(15, 120)) as response:
            response.raise_for_status()
            response.raw.decode_content = False
            with path.open("xb") as stream:
                for block in iter(lambda: response.raw.read(1024 * 1024), b""):
                    count += len(block)
                    assert count <= ref["bytes"]
                    h.update(block)
                    stream.write(block)
        assert count == ref["bytes"] and h.hexdigest() == ref["sha256"]
        saved[name] = dict(bytes=count, sha256=h.hexdigest())
    task.reload()
    assert str(task.status) == "completed" and artifact_snapshot(task) == refs
    terminal = json.loads((output / "unit9-independent-terminal").read_bytes())
    complete = json.loads((output / "unit9-unit9-complete.json").read_bytes())
    six_name = "unit9-collection--independent-output-prefilter--unit9-six-checks-terminal-full-readback.json"
    six = json.loads((output / six_name).read_bytes())
    assert terminal["task_id"] == task.id and terminal["producer_task_id"] == PRODUCER
    assert terminal["original_six_checks_and_terminal_SHA_passed"] is True
    assert terminal["receipt_SHA256"] == saved["unit9-unit9-complete.json"]["sha256"]
    assert complete["producer_task_id"] == PRODUCER
    assert complete["receipt_SHA256"] == saved[six_name]["sha256"]
    assert six["complete_unit9_six_independent_checks_passed"] is True
    inventory = json.loads((output / "unit9-native-full-SHA-inventory").read_bytes())
    for item in inventory["files"]:
        name = "unit9-" + item["path"].replace("/", "--")
        if item["bytes"] <= 2 * 1024**2:
            assert name in saved
            assert saved[name] == {key: item[key] for key in ("bytes", "sha256")}
    result = dict(at=datetime.datetime.now().astimezone().isoformat(), task_id=task.id, producer_task_id=PRODUCER, unit_index=9, events=147, factor_rows=12189, independent_source_SHA256=INDEPENDENT_SHA, registered_artifacts=saved, registered_full_SHA_and_terminal_receipt_links_passed=True, inventory_links_passed=True, formal_coverage_join_pending=True, full81_accepted=False, automatic_retry=False)
    with (output / "registered-readback-complete.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return str(output / "registered-readback-complete.json")


def main():
    assert sys.platform == "linux"
    assert digest(DISPATCH.read_bytes()) == DISPATCH_SHA
    grant_sha = digest(GRANT.read_bytes())
    contract = json.loads(GRANT.read_bytes())
    assert contract["scope"] == "V2V-unit9-first-production-and-six-checks-once"
    assert contract["production_attempts"] == contract["independent_attempts"] == 1
    assert contract["automatic_retry"] is False
    sub = json.loads((R / "unit9-production-submission.json").read_bytes())
    assert sub["task_id"] == PRODUCER and sub["source_sha256"] == PRODUCTION_SHA
    with (R / "unit9-chain-controller.once.json").open("x") as stream:
        json.dump(dict(pid=os.getpid(), producer_task_id=PRODUCER, grant_SHA256=grant_sha, controller_SHA256=digest(Path(__file__).read_bytes())), stream)
    os.environ["CLEARML_API_HOST"] = "http://10.100.35.118:8008"
    os.environ["CLEARML_FILES_HOST"] = "http://10.100.34.118:8081"
    from clearml import Task
    from clearml.backend_api.session.client import APIClient

    route = next(n for n in ast.walk(ast.parse(DISPATCH.read_bytes())) if isinstance(n, ast.FunctionDef) and n.name == "resources")
    ns = dict(datetime=datetime, client=APIClient())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(route)], type_ignores=[])), "sealed-unit9-resource-gate", "exec"), ns)
    while True:
        assert digest(DISPATCH.read_bytes()) == DISPATCH_SHA and digest(GRANT.read_bytes()) == grant_sha
        producer = Task.get_task(task_id=PRODUCER)
        assert digest(producer.data.script.diff.encode()) == PRODUCTION_SHA
        status = str(producer.status)
        if status in ("failed", "stopped", "closed"):
            fresh_state(stage="needs_attention", reason="original_production_terminal_unsuccessful", producer_status=status)
            return
        if status != "completed":
            fresh_state(stage="waiting_original_production", producer_status=status, worker=producer.data.to_dict().get("last_worker"))
            time.sleep(300)
            continue
        independent_sub = R / "unit9-independent-submission.json"
        if not independent_sub.exists():
            if (R / "unit9-independent-dispatch.once.json").exists():
                fresh_state(stage="needs_attention", reason="independent_claim_exists_without_submission")
                return
            try:
                ns["resources"]()
            except AssertionError as error:
                fresh_state(stage="waiting_idle_four_card_worker", reason=str(error) or "sealed_physical_resource_gate")
                time.sleep(300)
                continue
            with (R / "unit9-chain-independent-dispatch.log").open("x") as stream:
                process = subprocess.run([sys.executable, "-B", str(DISPATCH), "--stage", "independent", "--grant", str(GRANT), "--grant-SHA256", grant_sha], stdout=stream, stderr=subprocess.STDOUT)
            if process.returncode:
                fresh_state(stage="needs_attention", reason="independent_dispatch_returned_nonzero", exit_code=process.returncode)
                return
        independent_record = json.loads(independent_sub.read_bytes())
        independent = Task.get_task(task_id=independent_record["task_id"])
        assert digest(independent.data.script.diff.encode()) == INDEPENDENT_SHA
        status = str(independent.status)
        if status in ("failed", "stopped", "closed"):
            fresh_state(stage="needs_attention", reason="independent_terminal_unsuccessful", independent_task_id=independent.id, independent_status=status)
            return
        if status != "completed":
            fresh_state(stage="waiting_original_independent", independent_task_id=independent.id, independent_status=status)
            time.sleep(300)
            continue
        receipt = collect_registered(independent)
        fresh_state(stage="registered_readback_complete_formal_join_pending", independent_task_id=independent.id, receipt=receipt)
        return


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        fresh_state(stage="needs_attention", reason="controller_error", error_type=type(error).__name__)
        raise
