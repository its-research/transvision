"""Emit a standalone ClearML online staging entry without creating or enqueuing a task."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
ADMISSION = HERE.parent.parent

FOOTER = '''
def main():
    from clearml import Task
    assert __debug__ and sys.platform == "linux"
    name = "teacher2027 A100 stage exact full acceptance bindings once"
    task = Task.init(project_name="Thesis/Recover-Before-Fuse/Diagnostics", task_name=name,
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False, output_uri="http://10.100.34.118:8081")
    task.reload()
    assert task.id == os.environ["CLEARML_TASK_ID"] and task.name == name
    assert task.data.last_worker == "10.100.34.18-A100:gpu4,5,6,7"
    assert task.data.to_dict()["container"]["image"].endswith("@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb")
    assert digest(task.data.script.diff.encode()) == digest(Path(__file__).read_bytes())
    cache = Path("/clearml_agent_cache")
    mounts = [line for line in Path("/proc/self/mountinfo").read_text().splitlines() if line.split()[4] == str(cache)]
    assert len(mounts) == 1 and " - xfs " in mounts[0] and "rw" in mounts[0].split()[5].split(",")
    root = cache / ("teacher2027-full-oracle-binding-" + task.id)
    root.mkdir(mode=0o700)
    members = json.loads(zlib.decompress(base64.b64decode(BUNDLE)))
    code = root / "code"
    for key, value in members.items():
        path = code / key
        assert not Path(key).is_absolute() and ".." not in Path(key).parts
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = base64.b64decode(value)
        with path.open("xb") as stream:
            stream.write(raw)
    hist = code / "historical"
    prerequisite = prepare(root / "evidence", (hist / "final-oracle-handoff.json").read_bytes(),
                           (hist / "summary.json").read_bytes(), (hist / "registered.json").read_bytes())
    receipt = {"task": task.id, "source_task": TASK, "code": str(code), "evidence": str(root / "evidence"),
               "registered_code_sha256": {name: digest((code / name).read_bytes()) for name in members},
               "handoff_sha256": HANDOFF_SHA, "prerequisite_sha256": prerequisite,
               "native_readback_task": READBACK, "numerical_started": False}
    path = root / "full-bindings.json"
    with path.open("xb") as stream:
        stream.write(canonical(receipt))
    assert task.upload_artifact("full-bindings", artifact_object=path, wait_on_upload=True, retries=0)
    print(json.dumps(receipt), flush=True)
    task.close()

if __name__ == "__main__":
    main()
'''


def build():
    names = {f"historical/{name}": HERE / path for name, path in (
        ("final-oracle-handoff.json", "final-oracle-handoff.json"),
        ("registered.json", "readback/registered.json"), ("summary.json", "readback/summary.json"))}
    for path in (ADMISSION / "recovered-sources").glob("*.py"):
        names["recovered-sources/" + path.name] = path
    for name in ("run_teacher2027_low_disk.py", "low_disk_storage.py"):
        names["prepared/" + name] = ADMISSION / "prepared" / name
    for name in ("numeric.py", "join_final.py"):
        names[name] = HERE / name
    bundle = {key: base64.b64encode(path.read_bytes()).decode() for key, path in sorted(names.items())}
    blob = base64.b64encode(zlib.compress(json.dumps(bundle).encode(), 9)).decode()
    return (HERE / "prepare_binding.py").read_text() + "\nimport sys, base64, zlib\nBUNDLE = " + repr(blob) + "\n" + FOOTER


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source = build()
    compile(source, str(args.destination), "exec")
    with args.destination.open("x") as stream:
        stream.write(source)
    print(hashlib.sha256(source.encode()).hexdigest())
