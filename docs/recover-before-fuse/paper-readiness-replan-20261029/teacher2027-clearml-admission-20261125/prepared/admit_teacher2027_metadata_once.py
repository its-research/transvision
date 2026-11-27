"""Draft one-shot ClearML metadata gate; never a numerical acceptance runner.

Requires agent-provided RO original input and independent RW XFS output mounts.
Ordinary agent cache RW aliases are rejected, never remounted or chmodded.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import time

PRODUCER = "ee2b5167a542488e91292b7c68c47b8c"
ORACLE_TASK = "98b1b028defb433a947781c9b0b0c59f"
SOURCE_NAME = "rbf-teacher2027-production-" + PRODUCER
WORKER = "10.100.34.18-A100:gpu4,5,6,7"
IMAGE = "gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb"
PRODUCER_SHA = "bb6957677b4818c9931acfdc1d35351d80d997f69fbf8a536707f67a04c2998e"
RECIPE = "c0fa98c8f4ddeaf9581cbc5404ad6422335136331999ee0e856b3ec8621e77d9"
INVENTORY_SHA = "32bfc6b1b8774204a687501b0a82a2e6a9ff2c6252f465de5688b36d15fd1797"
ORACLE_PENDING_BYTES = 3053823815 + 3199895655
EXPANDED_ORACLE = 3199895655
NAMES = {"audit.jsonl", "plan.json", "predictions.jsonl", "receipt.json",
         "resources.json", "sequence-0.sqlite", "timings.json"}
UUIDS = {"4c2f5864-985f-a768-63f4-8e018a8722fb", "decfb0b5-3433-6a46-d51f-e3e295928133",
         "fb345e2e-e231-9037-fbd3-ba0218db9997", "fca4bf43-c561-4454-5a83-74680cf58784"}
READBACK_PINS = {
    "summary.json": "27011e0ba9404485d2c8d99a5a0b7945a0be4c5d0a83275997c3b17d21b96e61",
    "receipt.json": "9c33cb5c4127e1a9a949c90696c4d456df3c360708528a3b28500f001157e046",
    "exclusive-source-manifest.json": "ed8154589c23498ec4b40a7084444c80d7330f0f3e080db93f4906b93cb0a337",
    "registered.json": "a44f5d33889a0443eddc155fdefc5976e318123ca5b1f22678840a40afeb65cb",
    "replay-rank0.json": "0fe7d3d3bb73fe77c2fb5a73ef19d08f4800a83921d8a1049630996dceef485c",
    "replay-rank1.json": "f6d7e68c2de2a4c5cfeed50a35512702e0f6dfc96311fe7eb5b9b21965c659d8",
    "replay-rank2.json": "85b5459f4d158081abf89fac9b4d64aa9bbc46ba4bcac3e705ce85837d133e3b",
    "replay-rank3.json": "c4460943177693ef4409a9f9531349ca916f643a286b5ee2eeb7b8255a210f28",
}


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def metadata(st):
    return {key: getattr(st, "st_" + key) for key in
            ("dev", "ino", "mode", "size", "mtime_ns", "ctime_ns")}


def exact_path(path):
    path = path.absolute()
    require(path.resolve(strict=True) == path, "symlink/path alias rejected: " + str(path))
    for part in (path, *path.parents):
        require(not part.is_symlink(), "symlink ancestor rejected")
    return path


def small_bytes(path, limit=20 * 1024**2):
    path = exact_path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_size <= limit, "small evidence limit/type")
        chunks = []
        while True:
            chunk = os.read(fd, min(1024**2, limit + 1 - sum(map(len, chunks))))
            if not chunk:
                break
            chunks.append(chunk)
            require(sum(map(len, chunks)) <= limit, "small evidence grew beyond limit")
        raw = b"".join(chunks)
        require(metadata(before) == metadata(os.fstat(fd)) == metadata(path.lstat()), "small evidence changed")
        require(len(raw) == before.st_size, "small evidence incomplete")
        return raw
    finally:
        os.close(fd)


def pinned_json(path, pin, size=None):
    raw = small_bytes(path)
    require(hashlib.sha256(raw).hexdigest() == pin, "pinned small metadata SHA mismatch: " + path.name)
    if size is not None:
        require(len(raw) == size, "small metadata size mismatch")
    return json.loads(raw)


def unescape_mount(value):
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def read_mounts():
    rows = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        a, b = left.split(), right.split()
        rows.append({"id": int(a[0]), "parent": int(a[1]), "device": a[2],
                     "root": unescape_mount(a[3]), "point": unescape_mount(a[4]),
                     "flags": a[5].split(","), "fs": b[0], "super_flags": b[2].split(",")})
    return rows


def containing_mount(path, mounts):
    matches = [row for row in mounts if path.is_relative_to(Path(row["point"]))]
    require(bool(matches), "mount identity unavailable")
    return max(matches, key=lambda row: (len(Path(row["point"]).parts), row["id"]))


def verify_mounts(source, output, mounts):
    src, dst = containing_mount(source, mounts), containing_mount(output, mounts)
    require(src["point"] == str(source) and src["fs"] == "xfs" and "ro" in src["flags"],
            "source must be an actual dedicated RO XFS mount")
    require(PurePosixPath(src["root"]).name == SOURCE_NAME, "unexpected filesystem source root")
    require(dst["fs"] == "xfs" and "rw" in dst["flags"], "output must be RW XFS")
    require(not output.is_relative_to(source) and not source.is_relative_to(output), "source/output overlap")
    aliases = []
    for row in mounts:
        point, root = Path(row["point"]), PurePosixPath(row["root"])
        if point.is_relative_to(source) and "rw" in row["flags"]:
            aliases.append({"reason": "RW descendant of source", "mount": row})
        if row["device"] == src["device"] and "rw" in row["flags"]:
            original_root = PurePosixPath(src["root"])
            if original_root.is_relative_to(root) or root.is_relative_to(original_root):
                aliases.append({"reason": "RW alias of original filesystem subtree", "mount": row})
    require(not aliases, "writable original-source alias detected: " + json.dumps(aliases))
    require(not any(Path(p).exists() for p in ("/var/run/docker.sock", "/run/docker.sock")), "Docker socket exposed")
    status = Path("/proc/self/status").read_text()
    cap = int(re.search(r"^CapEff:\s*([0-9a-f]+)$", status, re.M)[1], 16)
    require(not cap & (1 << 21), "CAP_SYS_ADMIN not allowed")
    return {"source": src, "output": dst, "writable_source_aliases": aliases, "cap_sys_admin": False}


def load_evidence(inventory_path, readback):
    inventory = pinned_json(inventory_path, INVENTORY_SHA, 8129)
    docs = {name: pinned_json(readback / name, pin) for name, pin in READBACK_PINS.items()}
    require(inventory["task_id"] == PRODUCER and inventory["expanded_input_bytes"] == EXPANDED_ORACLE,
            "inventory source/expanded-input binding")
    require(set(inventory["ranks"]) == {f"rank-{r}" for r in range(4)}, "four rank inventory required")
    receipt = docs["receipt.json"]
    require(receipt["task_id"] == PRODUCER and receipt["all_46_sequences_7445_events_completed"] is True,
            "producer completion receipt binding")
    owners = {f"rank-{r['rank']}": [s["sequence_id"] for s in r["sequences"]] for r in receipt["ranks"]}
    sequences = sorted(s for group in owners.values() for s in group)
    require(len(sequences) == len(set(sequences)) == 46, "exact46 unique sequences required")
    for rank in range(4):
        key = f"rank-{rank}"
        require(owners[key] == sequences[rank::4], "changed original four-rank ownership")
        rows = docs[f"replay-rank{rank}.json"]
        require(set(rows) == set(inventory["ranks"][key]) == set(owners[key]), "rank manifest coverage")
        for sid, files in rows.items():
            require(set(files) == set(inventory["ranks"][key][sid]) == NAMES, "exact seven original files required")
            for name, spec in files.items():
                require(type(spec["bytes"]) is int and spec["bytes"] >= 0, "invalid member size")
                require(spec["bytes"] == inventory["ranks"][key][sid][name], "inventory/readback size join")
                require(re.fullmatch(r"[a-f0-9]{64}", spec["sha256"]) is not None, "missing member SHA pin")
    require(sum(len(v) for rows in inventory["ranks"].values() for v in rows.values()) == 322, "322 member coverage")
    return inventory, docs


def current_clearml_identity(args, docs):
    from clearml import Task
    from clearml.backend_api.session import Session
    require(os.environ.get("CLEARML_TASK_ID") == args.expected_task_id, "must run as exact pre-created ClearML task")
    task = Task.get_task(task_id=args.expected_task_id)
    task.reload()
    raw = small_bytes(Path(__file__), 1024**2)
    require(hashlib.sha256(raw).hexdigest() == args.entry_sha256, "entry source pin")
    require(hashlib.sha256(task.data.script.diff.encode()).hexdigest() == args.entry_sha256, "registered entry source pin")
    require(str(task.status) == "in_progress" and task.data.last_worker == WORKER, "assigned task/worker binding")
    require(task.data.to_dict()["container"]["image"] == IMAGE, "frozen image changed")
    producer = Task.get_task(task_id=PRODUCER)
    producer.reload()
    require(str(producer.status) == "completed", "producer not completed")
    require(hashlib.sha256(producer.data.script.diff.encode()).hexdigest() == PRODUCER_SHA, "producer source changed")
    plan = json.loads(producer.get_parameters()["General/plan"])
    require(hashlib.sha256(canonical(plan)).hexdigest() == RECIPE, "producer recipe changed")
    registered = {key: {"bytes": a.size, "sha256": a.hash, "uri": a.url} for key, a in producer.artifacts.items()}
    require(registered == docs["registered.json"], "current full producer registrations differ from pinned final readback")
    oracle = Task.get_task(task_id=ORACLE_TASK)
    oracle.reload()
    a = oracle.artifacts["teacher2027-final-oracle-inputs"]
    require(str(oracle.status) == "completed" and (a.size, a.hash) ==
            (3053823815, "3d4cbe7700a13f18767ec7f7964d1d3bb1fdc46c15872a4c042d6bfa1fd6ee48"), "oracle registration changed")
    session = Session()
    response = session.send_request(service="workers", action="get_all", json={"last_seen": 150})
    response.raise_for_status()
    workers = response.json()["data"]["workers"]
    same_host = [w for w in workers if w["id"].startswith("10.100.34.18-A100:")]
    current = [w for w in same_host if w["id"] == WORKER]
    require(len(current) == 1 and (current[0].get("task") or {}).get("id") == task.id, "fresh worker claim missing")
    for worker in same_host:
        claim = worker.get("task") or {}
        if claim and worker["id"] != WORKER:
            match = re.fullmatch(r"10\.100\.34\.18-A100:gpu([0-7](?:,[0-7])*)", worker["id"])
            require(match is not None, "unknown same-host worker GPU map")
            require(not set(map(int, match[1].split(","))).intersection({4, 5, 6, 7}), "overlapping worker claim")
    gpu_raw = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader,nounits"],
                             check=True, capture_output=True, text=True, timeout=20).stdout
    gpus = [{"uuid": row[0].strip().removeprefix("GPU-"), "name": row[1].strip(),
             "memory_MiB": int(row[2])} for row in csv.reader(io.StringIO(gpu_raw))]
    require(len(gpus) == 4 and {g["uuid"] for g in gpus} == UUIDS, "actual four GPU UUID binding")
    require(all(g["name"] == "NVIDIA A100-PCIE-40GB" for g in gpus), "GPU type changed")
    process_raw = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
                                 check=True, capture_output=True, text=True, timeout=20).stdout
    processes = [{"uuid": row[0].strip().removeprefix("GPU-"), "pid": int(row[1])}
                 for row in csv.reader(io.StringIO(process_raw)) if row]
    require(not any(row["uuid"] in UUIDS for row in processes), "assigned GPU group has pre-existing compute processes")
    return task, {"task_id": task.id, "worker": WORKER, "four_actual_gpus": gpus,
                  "assigned_GPU_compute_processes": [],
                  "worker_claims": [{"id": w["id"], "task": (w.get("task") or {}).get("id")} for w in same_host]}


def inspect_322(source, inventory):
    result = []
    for rank, sequences in sorted(inventory["ranks"].items()):
        rank_dir = exact_path(source / rank)
        require(set(os.listdir(rank_dir)) == set(sequences), "extra/missing rank sequence directories")
        for sid, files in sorted(sequences.items()):
            directory = exact_path(rank_dir / sid)
            require(set(os.listdir(directory)) == NAMES, "unexpected files or SQLite sidecars")
            for name, size in sorted(files.items()):
                path = directory / name
                before = path.lstat()
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    opened = os.fstat(fd)
                    require(stat.S_ISREG(opened.st_mode) and opened.st_size == size, "member type/size changed")
                    require(metadata(before) == metadata(opened) == metadata(os.fstat(fd)) == metadata(path.lstat()),
                            "member metadata unstable")
                    result.append({"relative_path": str(path.relative_to(source)), **metadata(opened)})
                finally:
                    os.close(fd)
    require(len(result) == 322, "member inspection incomplete")
    return result


def low_retention_capacity(args, docs):
    # A low threshold is only valid for the new release-after-readback lifecycle.
    # The historical retain-all runner and frozen numerical modules stay intact.
    module_path = Path(__file__).with_name("low_disk_storage.py")
    raw = small_bytes(module_path, 1024**2)
    require(hashlib.sha256(raw).hexdigest() == args.storage_module_sha256, "storage module source pin")
    runner_raw = small_bytes(args.low_disk_runner, 1024**2)
    require(hashlib.sha256(runner_raw).hexdigest() == args.low_disk_runner_sha256, "low-retention runner source pin")
    spec = importlib.util.spec_from_file_location("low_disk_storage", module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    coverage = {sid: files for rank in range(4)
                for sid, files in docs[f"replay-rank{rank}.json"].items()}
    plan = module.make_capacity_plan(
        coverage, concurrency=1, oracle_pending_bytes=ORACLE_PENDING_BYTES,
        source_pending_bytes=0, reserve_bytes=args.reserve_bytes,
        expected_native_bytes=651453698617, expected_payload_bytes=651450939073)
    plan["low_disk_runner_sha256"] = args.low_disk_runner_sha256
    plan["storage_module_sha256"] = args.storage_module_sha256
    plan["note"] = ("Source already exists and is reflected in f_bavail. Both oracle forms "
                    "are conservatively budgeted here. Serial only: a slot is not reused "
                    "until actual exit, independent report readback and cleanup complete.")
    return plan


def run(args, report, handles):
    require(sys.platform == "linux" and not sys.flags.optimize, "Linux non-optimized Python required")
    require(type(args.reserve_bytes) is int and args.reserve_bytes > 0, "explicit positive reserve required")
    source, output = exact_path(args.source), exact_path(args.output)
    require(source.is_dir() and output.is_dir(), "source/output must exist as agent-provided directories")
    inventory, docs = load_evidence(exact_path(args.inventory), exact_path(args.readback))
    report["small_evidence_pins_verified"] = dict(READBACK_PINS, inventory=INVENTORY_SHA)
    task, identity = current_clearml_identity(args, docs)
    handles["task"] = task
    report["identity"] = identity
    mounts = read_mounts()
    report["mount_admission"] = verify_mounts(source, output, mounts)
    fs = os.statvfs(output)
    free = fs.f_frsize * fs.f_bavail
    plan = low_retention_capacity(args, docs)
    required = plan["required_additional_bytes"]
    report["capacity"] = {"available_bytes": free, "plan": plan, "required_bytes": required}
    require(free >= required, "insufficient current output capacity")
    report["runtime_resources"] = {"CPU_affinity": sorted(os.sched_getaffinity(0)),
                                   "meminfo": Path("/proc/meminfo").read_text(),
                                   "self_cgroup": Path("/proc/self/cgroup").read_text()}
    report["runtime_resources"]["cgroup_limits"] = {
        name: path.read_text() if path.is_file() else None
        for name in ("cpu.max", "cpuset.cpus.effective", "memory.max", "memory.swap.max")
        for path in [Path("/sys/fs/cgroup") / name]}
    report["members"] = inspect_322(source, inventory)
    require(read_mounts() == mounts, "mount topology changed during inspection")
    for row in report["members"]:
        require(metadata((source / row["relative_path"]).lstat()) ==
                {k: row[k] for k in ("dev", "ino", "mode", "size", "mtime_ns", "ctime_ns")}, "member changed after inspection")
    report["metadata_admission_passed"] = True
    return task


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "inventory", "readback"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--reserve-bytes", type=int, required=True)
    ap.add_argument("--expected-task-id", required=True)
    ap.add_argument("--entry-sha256", required=True)
    ap.add_argument("--low-disk-runner", type=Path, required=True)
    ap.add_argument("--low-disk-runner-sha256", required=True)
    ap.add_argument("--storage-module-sha256", required=True)
    args = ap.parse_args()
    require(os.environ.get("CLEARML_TASK_ID") == args.expected_task_id, "pre-created ClearML execution only")
    require(re.fullmatch(r"[a-f0-9]{32}", args.expected_task_id) is not None, "invalid task identity")
    require(re.fullmatch(r"[a-f0-9]{64}", args.entry_sha256) is not None, "invalid entry SHA")
    require(all(re.fullmatch(r"[a-f0-9]{64}", value) is not None for value in
                (args.low_disk_runner_sha256, args.storage_module_sha256)), "invalid low-retention source SHA")
    source, output = exact_path(args.source), exact_path(args.output)
    require(not output.is_relative_to(source) and not source.is_relative_to(output), "unsafe output/source overlap")
    output_mount = containing_mount(output, read_mounts())
    output_fs_root = PurePosixPath(output_mount["root"]) / output.relative_to(Path(output_mount["point"]))
    require(output_fs_root.name == "rbf-teacher2027-admission-" + args.expected_task_id,
            "output must be a dedicated directory named for this task")
    require(output_mount["fs"] == "xfs" and "rw" in output_mount["flags"], "safe RW XFS output required")
    claim = output / "admission-attempt.json"
    with claim.open("x") as f:
        json.dump({"task_id": args.expected_task_id, "started_utc_epoch": time.time(), "automatic_retry": False}, f)
    report = {"source_task": PRODUCER, "task_id": args.expected_task_id, "started_utc_epoch": time.time(),
              "metadata_admission_passed": False, "source_payload_hashed": False,
              "database_opened": False, "numerical_acceptance_started": False,
              "independent_numeric_accepted": False, "automatic_retry": False,
              "existing_tasks_modified": False}
    task, exit_code, handles = None, 1, {}
    try:
        task = run(args, report, handles)
        exit_code = 0
    except Exception as exc:
        report["error_type"], report["error"] = type(exc).__name__, str(exc)
    finally:
        task = handles.get("task", task)
        report["finished_utc_epoch"], report["entry_exit_code"] = time.time(), exit_code
        destination = output / "metadata-admission-result.json"
        with destination.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print(json.dumps({"metadata_admission_passed": report["metadata_admission_passed"],
                          "entry_exit_code": exit_code, "result_path": str(destination)}), flush=True)
        if exit_code:
            print(report.get("error", "admission failed"), file=sys.stderr, flush=True)
        if task is not None:
            require(task.upload_artifact("metadata-admission-result", artifact_object=str(destination),
                                         wait_on_upload=True, retries=0, delete_after_upload=False), "report upload failed")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
