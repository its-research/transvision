"""Read the submitted unit 14 diagnostic and verify its preserved rollback evidence."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path("/home/lbin/rbf-V2V-unit14-static-candidate-preparation-20261110/single-event-diagnostic-20261112")
FAILURE = Path("/home/lbin/rbf-V2V-unit14-failure-readback-20261112")
CONTRACT = "0aa250affdebdb97e56a055e468cb5ba47b9a2560b0341ef9df11c9fa55ad4fb"
OUT = FAILURE / "single-event-registered-readback-once"


def main():
    from clearml import Task

    receipt = json.loads((ROOT / "single-event-dispatch-once.json").read_bytes())
    assert receipt["contract_sha256"] == CONTRACT and receipt["action"] == "dispatch"
    assert receipt["stage"] == "submitted"
    task = Task.get_task(task_id=receipt["task_id"])
    task.reload()
    status = str(task.status)
    if status not in ("completed", "failed", "stopped"):
        print(json.dumps(dict(task_id=task.id, platform_status=status, collecting=False)))
        return
    assert task.data.script.diff == (ROOT / "single-event-remote-loader.py").read_text()
    assert not OUT.exists()
    original = ROOT / "collect_single_event.py"
    ready = json.loads((ROOT / "single-event-release-readiness.json").read_bytes())
    original_raw = original.read_bytes()
    assert hashlib.sha256(original_raw).hexdigest() == ready["helpers"][original.name]["sha256"]
    source = ast.parse(original_raw)
    old = "/Volumes/Data/test/recover-before-fuse/"
    paths = [node for node in ast.walk(source) if isinstance(node, ast.Constant) and node.value == old]
    assert len(paths) == 1
    paths[0].value = str(FAILURE) + "/"
    collector = ROOT / "collect_unit14_registered_readback_once.py"
    raw = (ast.unparse(source) + "\n").encode()
    with collector.open("xb") as stream:
        stream.write(raw)
    subprocess.run([
        sys.executable, "-B", str(collector), "--task-id", task.id,
        "--contract", str(ROOT / "single-event-contract.json"), "--contract-sha256", CONTRACT,
        "--original-database", str(FAILURE / "committed.sqlite"), "--output", str(OUT),
    ], check=True)


if __name__ == "__main__":
    main()
