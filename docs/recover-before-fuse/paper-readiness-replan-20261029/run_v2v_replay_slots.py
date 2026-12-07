"""Supervise independent replay commands inside one admitted four-GPU worker."""
import json
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path


def run_slots(jobs, output, environment):
    """Run one command per physical UUID and record each exit independently."""
    jobs = tuple(jobs)
    if not 1 <= len(jobs) <= 4:
        raise ValueError("Expected one to four replay jobs")
    units = {job["unit"] for job in jobs}
    devices = {job["gpu_uuid"] for job in jobs}
    if len(units) != len(jobs) or len(devices) != len(jobs):
        raise ValueError("Each replay needs its own unit and physical GPU")
    output = Path(output)
    output.mkdir()
    results = {}
    running = {}
    with ExitStack() as stack:
        try:
            for job in jobs:
                unit = job["unit"]
                env = dict(environment, CUDA_VISIBLE_DEVICES=job["gpu_uuid"])
                log = stack.enter_context((output / f"unit{unit}.log").open("xb"))
                try:
                    child = subprocess.Popen(job["command"], env=env, stdout=log,
                                             stderr=subprocess.STDOUT)
                except OSError as error:
                    results[unit] = {"launch_error": str(error)}
                    continue
                running[unit] = child
            while running:
                for unit, child in list(running.items()):
                    status = child.poll()
                    if status is not None:
                        results[unit] = {"exit_code": status}
                        del running[unit]
                if running:
                    time.sleep(1)
        finally:
            for child in running.values():
                child.terminate()
            for child in running.values():
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    for job in jobs:
        results[job["unit"]]["gpu_uuid"] = job["gpu_uuid"]
    temporary = output / "results.pending"
    with temporary.open("x") as stream:
        json.dump(results, stream, indent=2)
    os.replace(temporary, output / "results.json")
    return results


def run_native_replays(root, slots, environment):
    """Replay and seal each unit using inputs staged by the worker's admission step."""
    import hashlib
    import sys

    root = Path(root).resolve(strict=True)
    slots = tuple(slots)
    support = root / "continuation"
    manifest = root / "runtime-output-prefilter-manifest.json"
    inventory = support / "execution-units.json"
    inventory_bytes = inventory.read_bytes()
    units = json.loads(inventory_bytes)["units"]
    inventory_sha = hashlib.sha256(inventory_bytes).hexdigest()
    if inventory_sha != "028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d":
        raise ValueError("Original inventory digest differs")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    jobs = []
    for number, uuid in slots:
        if type(number) is not int or not 0 <= number < len(units):
            raise ValueError(f"Invalid execution unit {number}")
        output = root / f"complete-unit-{number:04d}"
        if output.exists():
            raise FileExistsError(output)
        jobs.append(dict(unit=number, gpu_uuid=uuid, command=[
            sys.executable, "-I", str(support / "run_original_sequence_replay_candidate.py"),
            "--runtime", str(root / "runtime"), "--runtime-manifest", str(manifest),
            "--runtime-manifest-sha256", manifest_sha, "--units", str(inventory),
            "--units-sha256", inventory_sha, "--inputs", str(root), "--device", "cuda:0",
            "--output", str(output), "--unit-index", str(number), "--execute",
        ]))
    results = run_slots(jobs, root / "parallel-replay", environment)
    for number, result in results.items():
        if result.get("exit_code") != 0:
            continue
        unit = units[number]
        inputs = root / f"seed{unit['seed']}"
        case = json.loads((inputs / "deployment-plan.json").read_bytes())["cases"][unit["case_index"]]
        seal = root / f"unit{number}-seal.json"
        command = [
            sys.executable, "-I", str(support / "verify_original_sequence_seal.py"),
            "--root", str(root / f"complete-unit-{number:04d}" / "replay"),
            "--units", str(inventory), "--units-sha256", inventory_sha,
            "--unit-index", str(number), "--configuration", str(inputs / case["configuration"]),
            "--schedule", str(inputs / case["schedule"]), "--report", str(seal),
        ]
        with (root / "parallel-replay" / f"unit{number}-seal.log").open("xb") as log:
            completed = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        result["seal_exit_code"] = completed.returncode
        if completed.returncode == 0:
            result["seal_sha256"] = hashlib.sha256(seal.read_bytes()).hexdigest()
    with (root / "parallel-replay" / "sealed-results.json").open("x") as stream:
        json.dump(results, stream, indent=2)
    return results


def register_replay_artifacts(task, root, results):
    """Register independently named evidence for each replay and seal outcome."""
    import hashlib
    import tarfile

    root = Path(root)
    logs = root / "parallel-replay"
    records = {}

    def register(name, path):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if not task.upload_artifact(name, artifact_object=str(path), wait_on_upload=True):
            raise RuntimeError(f"Artifact upload failed: {name}")
        task.reload()
        asset = task.artifacts[name]
        if asset.hash != digest or asset.size != path.stat().st_size:
            raise ValueError(f"Registered artifact differs: {name}")
        return {"name": name, "bytes": asset.size, "sha256": digest}

    for unit, result in results.items():
        prefix = f"unit{unit}"
        record = records[unit] = dict(result, artifacts={})
        artifacts = record["artifacts"]
        try:
            artifacts["log"] = register(f"{prefix}-replay-log", logs / f"{prefix}.log")
            if "seal_exit_code" in result:
                artifacts["seal_log"] = register(f"{prefix}-seal-log", logs / f"{prefix}-seal.log")
            successful = result.get("exit_code") == result.get("seal_exit_code") == 0
            if successful:
                artifacts["seal"] = register(f"{prefix}-seal", root / f"{prefix}-seal.json")
                if artifacts["seal"]["sha256"] != result["seal_sha256"]:
                    raise ValueError(f"Seal changed for {prefix}")
            directory = root / f"complete-unit-{unit:04d}"
            if directory.is_dir():
                label = "archive" if successful else "failed-partial"
                archive = root / f"{prefix}-{label}.tar.gz"
                with tarfile.open(archive, "x:gz") as stream:
                    stream.add(directory, arcname=directory.name)
                artifacts[label] = register(f"{prefix}-{label}", archive)
            elif successful:
                raise FileNotFoundError(directory)
        except Exception as error:
            record["registration_error"] = f"{type(error).__name__}: {error}"
    summary = logs / "registered-results.json"
    with summary.open("x") as stream:
        json.dump(records, stream, indent=2)
    register("parallel-replay-registered-results", summary)
    return records
