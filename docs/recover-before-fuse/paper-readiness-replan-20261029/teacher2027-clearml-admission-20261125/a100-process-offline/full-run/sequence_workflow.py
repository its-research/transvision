"""ClearML-only per-sequence producer, independent reader, and terminal cleanup entry."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import types
from urllib.parse import urlsplit
import zlib

if not __debug__:
    raise RuntimeError("Python assertions must be enabled")

CONFIG = None
MODULES = None
CACHE = Path("/clearml_agent_cache")
BIND_TASK = "5d2133a250ea4ec68294527c88db9d49"
BIND_ENTRY = "a96a2155f57d12aca43f7055ccdd09013c50f339db356b0166ec3a70247318d3"
BIND_NAME = "teacher2027-full-oracle-binding-" + BIND_TASK
CODE = Path("/teacher2027-code")
EVIDENCE = Path("/teacher2027-evidence")
SOURCE = "ee2b5167a542488e91292b7c68c47b8c"
HIST = "1b6ac357ab07098b16441b0e7440e5d1abc0d6426717a2f340a05a518a68b636"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def modules():
    loaded = []
    for name in ("split_gate", "storage"):
        mod = types.ModuleType(name)
        mod.__file__ = "<bound-" + name + ">"
        sys.modules[name] = mod
        exec(compile(MODULES[name], mod.__file__, "exec"), mod.__dict__)
        loaded.append(mod)
    return loaded


def title(mode, sid):
    return "teacher2027 A100 frozen full numerical " + mode + " " + sid + " once"


def artifact_identity(artifact):
    return artifact.url, artifact.size, artifact.hash


def download(task, key, destination, expected_sha, cap_bytes):
    from clearml.backend_api.session import Session
    import requests

    task.reload()
    assert str(task.status) == "completed"
    url, size, digest = artifact_identity(task.artifacts[key])
    assert type(size) is int and 0 <= size <= cap_bytes and digest == expected_sha and re.fullmatch("[a-f0-9]{64}", digest)
    parsed = urlsplit(url)
    assert parsed.scheme == "http" and parsed.netloc in ("10.100.34.118:8081", "10.100.35.118:8081")
    assert not parsed.query and not parsed.fragment
    configured = urlsplit(Session.get_files_server_host())
    assert configured.scheme == "http" and configured.netloc in ("10.100.34.118:8081", "10.100.35.118:8081")
    assert not configured.path and not configured.query and not configured.fragment
    request_url = parsed._replace(netloc=configured.netloc).geturl()
    headers = Session().add_auth_headers({"Accept-Encoding": "identity"})
    h = hashlib.sha256()
    count = 0
    with requests.Session() as transport:
        transport.trust_env = False
        with transport.get(request_url, headers=headers, stream=True, allow_redirects=False, timeout=(10, 90)) as response:
            assert response.status_code == 200
            with destination.open("xb") as stream:
                for block in response.iter_content(1024**2):
                    count += len(block)
                    assert count <= size
                    h.update(block)
                    stream.write(block)
    assert count == size and h.hexdigest() == expected_sha
    task.reload()
    assert str(task.status) == "completed" and artifact_identity(task.artifacts[key]) == (url, size, digest)
    return {"producer_task_id": task.id, "key": key, "uri": url, "bytes": size, "sha256": digest}


def current(task_id, entry_sha, gate):
    from clearml import Task

    task = Task.get_task(task_id=task_id)
    task.reload()
    assert str(task.status) == "completed" and task.data.last_worker == gate.WORKER
    assert task.data.to_dict()["container"]["image"] == gate.IMAGE
    assert sha(task.data.script.diff.encode()) == entry_sha
    return task


def directory(sid, mode="producer"):
    return CACHE / ("teacher2027-full-numeric-" + mode + "-" + sid)


def mounts(gate, mode, sid):
    original = gate.arguments()
    src = gate.HOST_CACHE / BIND_NAME
    extra = [(src / "code", CODE), (src / "evidence", EVIDENCE), (src, CACHE / BIND_NAME)]
    if mode == "reader":
        name = directory(sid).name
        extra.append((gate.HOST_CACHE / name, CACHE / name))
    return original + " " + " ".join("--mount type=bind,src=" + str(a) + ",dst=" + str(b) + ",readonly"
                                     for a, b in extra)


def expected(gate, sid):
    assert sha((EVIDENCE / "final-oracle-handoff.json").read_bytes()) == HIST
    handoff = json.loads((EVIDENCE / "final-oracle-handoff.json").read_bytes())
    readback = EVIDENCE / "readback"
    pins = handoff["readback_files_sha256"]
    for name, pin in pins.items():
        assert gate.file_sha(readback / name) == pin
    ranks = [json.loads((readback / f"replay-rank{i}.json").read_bytes()) for i in range(4)]
    hit = [(i, rank[sid]) for i, rank in enumerate(ranks) if sid in rank]
    assert len(hit) == 1
    i, native_files = hit[0]
    proof = json.loads((readback / "receipt.json").read_bytes())
    assert proof["task_id"] == SOURCE
    sequence = [r for rank in proof["ranks"] if rank["rank"] == i for r in rank["sequences"] if r["sequence_id"] == sid]
    assert len(sequence) == 1 and sequence[0]["completed"] is True
    row = sequence[0]
    return (CACHE / gate.PRODUCTION / f"rank-{i}" / sid, native_files, row["expected_events"],
            row["factor_parity"]["expected_rows"], proof["plan"]["final_refit_model_sha256"])


def base(gate, config):
    result, _ = gate.registered(BIND_TASK, BIND_ENTRY, "full-bindings", config["bindings_sha256"])
    assert result["task"] == BIND_TASK and result["handoff_sha256"] == HIST and result["source_task"] == SOURCE
    assert result["native_readback_task"] == "c35355c6bba948168081b6c00cc35e96" and result["numerical_started"] is False
    for path in (CODE, EVIDENCE, CACHE / BIND_NAME):
        assert path.resolve(strict=True) == path and os.statvfs(path).f_flag & os.ST_RDONLY
    assert CODE.samefile(CACHE / BIND_NAME / "code") and EVIDENCE.samefile(CACHE / BIND_NAME / "evidence")
    assert gate.file_sha(EVIDENCE / "prerequisite.json") == result["prerequisite_sha256"]
    for name, digest in result["registered_code_sha256"].items():
        assert (CODE / name).resolve(strict=True) == CODE / name and gate.file_sha(CODE / name) == digest
    return result


def publish(task, key, path):
    assert task.upload_artifact(key, artifact_object=path, wait_on_upload=True, retries=0), key


def qualified_action(config, gate, temp):
    binding = config["action"]
    task = current(binding["task_id"], binding["entry_sha256"], gate)
    proof, _ = gate.registered(task.id, binding["entry_sha256"], "action-diagnostic.json", binding["receipt_sha256"])
    final = proof["final_report"]
    assert proof["task_id"] == task.id and proof["worker"] == gate.WORKER and proof["sequence"] == "0010"
    assert proof["diagnostic_oracle_sha256"] == gate.ORACLE_SHA
    assert proof["child_started"] is proof["action_diagnostic_completed"] is True
    assert type(proof["actual_exit"]) is type(proof["normalized_exit"]) is int
    assert proof["actual_exit"] == proof["normalized_exit"] == proof["preparation_exit"] == 0
    assert proof["binding"] == config["admission"] and proof["numerical_acceptance"] is False
    gate.verify_preparation(proof["gpu_preparation"])
    assert final["database_sha256"] == final["action"]["database_sha256"] == gate.DB_SHA
    assert final["action_diagnostic_completed"] is True and final["action"]["events"] == 124
    assert final["action"]["capacity_undecided_counted_as_optimal"] is False
    assert final["action"]["bounded_search_gap_and_shared_budget_verified"] is True
    assert set(proof["logs"]) == {"prep.stdout","prep.stderr","action.stdout","action.stderr"}
    for name, record in proof["logs"].items():
        observed = download(task, name, temp / name, record["sha256"], 512 * 1024**2)
        assert observed["bytes"] == record["bytes"]
    with (temp / "action.stdout").open("rb") as stream:
        last = None
        for line in stream:
            if line.strip():
                last = line
        assert json.loads(last) == final


def build_archive(storage, root, descriptor, destination):
    with tarfile.open(destination, "x:gz") as tar:
        for item in descriptor["required_archive_members"]:
            path = storage._under(root / item["path"], root)
            proof = storage._file(path)
            assert (proof["bytes"], proof["sha256"]) == (item["bytes"], item["sha256"])
            tar.add(path, arcname=item["path"], recursive=False)


def emit_failure(task, gate, root, state):
    error = sys.exc_info()[1]
    state["failure"] = None if error is None else type(error).__name__ + ": " + str(error)
    logs = [root / name for name in ("prep.stdout", "prep.stderr", "numeric.stdout", "numeric.stderr")]
    state["logs"] = {p.name: {"bytes": p.stat().st_size, "sha256": gate.file_sha(p)} for p in logs if p.is_file()}
    gate.dump(root / "numeric-run.json", state)
    for p in [root / "numeric-run.json", *(p for p in logs if p.is_file())]:
        publish(task, p.name, p)
    task.flush(wait_for_uploads=True)


def producer(task, gate, storage, config, root):
    sid = config["sid"]
    state = {"task": task.id, "sequence_id": sid, "source_task": SOURCE, "actual_exit": None, "accepted": False,
             "worker": gate.WORKER, "image": gate.IMAGE, "full46_accepted": False}
    proc = None
    try:
        frozen_binding = base(gate, config)
        gate_files = gate.prerequisites(config["admission"])
        with tempfile.TemporaryDirectory() as tmp:
            qualified_action(config, gate, Path(tmp))
        predecessor(config, gate, "producer")
        gate.check_inputs()
        source, files, events, factors, model = expected(gate, sid)
        gate.dump(root / "full-source.json", {"sequence_id": sid, "original_files": files,
                  "events": events, "factors": factors, "model": model, "handoff_sha256": HIST})
        prep = root / "prep.py"
        prep.write_text(gate_files["prep.py"])
        with (root / "prep.stdout").open("xb") as stdout, (root / "prep.stderr").open("xb") as stderr:
            status = subprocess.run([sys.executable, "-IB", str(prep)], stdout=stdout, stderr=stderr,
                                    stdin=subprocess.DEVNULL, close_fds=True)
        state["preparation_exit"] = status.returncode
        status.check_returncode()
        gpu = json.loads((root / "prep.stdout").read_bytes().splitlines()[-1])
        gate.verify_preparation(gpu)
        state["gpu_preparation"] = gpu
        assert gate.interpreter_build_id(gate.PYTHON) == gate.BUILD_ID
        child_root = root / "work"
        child_root.mkdir(mode=0o700)
        os.chown(child_root, 65534, 65534)
        scratch = child_root / "scratch"
        scratch.mkdir(mode=0o700)
        os.chown(scratch, 65534, 65534)
        env = gate.child_env(scratch)
        assert subprocess.check_output([gate.PYTHON, "-IB", "--version"], env=env, text=True).strip() == "Python 3.12.3"
        filter_path = root / "restrict_child.py"
        filter_path.write_text(gate_files["restrict_child.py"])
        runner = root / "numeric.py"
        runner.write_text(MODULES["numeric"])
        for path in (filter_path, runner):
            path.chmod(0o444)
        command = [gate.PYTHON, "-IB", str(filter_path), "--writable", str(child_root), "--", gate.PYTHON,
                   "-IBu", "-X", "faulthandler", str(runner), "--code", str(CODE), "--evidence", str(EVIDENCE),
                   "--inputs", "/inputs", "--production", str(CACHE / gate.PRODUCTION), "--output", str(child_root),
                   "--sequence", sid, "--prerequisite-sha", frozen_binding["prerequisite_sha256"],
                   "--reserve-bytes", str(config["reserve_bytes"])]
        capacity_rows = {}
        for rank in range(4):
            capacity_rows.update(json.loads((EVIDENCE / f"readback/replay-rank{rank}.json").read_bytes()))
        capacity = storage.make_capacity_plan(capacity_rows, reserve_bytes=config["reserve_bytes"])
        reserve = capacity["reserve_budget"]

        def monitor():
            small = sum(p.stat().st_blocks * 512 for p in root.glob("*.std*") if p.is_file())
            temporary = 0
            for path in child_root.rglob("*"):
                assert not path.is_symlink()
                if not path.is_file():
                    continue
                rel = path.relative_to(child_root)
                if len(rel.parts) == 2 and rel.parts[0] == sid and rel.name in storage.DERIVED_TO_ORIGINAL:
                    continue
                allocation = path.stat().st_blocks * 512
                if rel.parts[0] == "scratch":
                    temporary += allocation
                else:
                    small += allocation
            assert small <= reserve["logs_and_final_evidence"] and temporary <= reserve["scratch"]
            fs = os.statvfs(root)
            assert fs.f_bavail * fs.f_frsize >= reserve["filesystem_rounding"], "storage reserve exhausted"

        with (root / "numeric.stdout").open("xb") as stdout, (root / "numeric.stderr").open("xb") as stderr:
            proc = subprocess.Popen(command, close_fds=True, start_new_session=True, cwd=child_root, env=env,
                                    stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
            storage.track_child(proc, task_id=task.id, sequence_id=sid)
            while proc.poll() is None:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    monitor()
        state["actual_exit"] = proc.wait()
        assert type(state["actual_exit"]) is int and state["actual_exit"] == 0
        for name in (sid, sid + "-independent.json"):
            (child_root / name).rename(root / name)
        descriptor = storage.prepare_cleanup_plan(task_id=task.id, sequence_id=sid, attempt_root=root,
            sequence_dir=root / sid, native_dir=source, native_files=files, process=proc,
            report_path=root / (sid + "-independent.json"), expected_events=events, expected_factors=factors,
            expected_model_sha256=model, evidence_files=[root / k for k in ("full-source.json", "prep.stdout", "prep.stderr")],
            log_files=[root / "numeric.stdout", root / "numeric.stderr"])
        archive = root / "evidence.tar.gz"
        build_archive(storage, root, descriptor, archive)
        publish(task, "sequence-evidence", archive)
        state.update(evidence_sha256=gate.file_sha(archive), plan_sha256=descriptor["plan_sha256"],
                     manifest_sha256=descriptor["evidence_manifest_sha256"], report_sha256=descriptor["plan"]["report_sha256"])
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        if proc is not None:
            state["actual_exit"] = proc.returncode
        emit_failure(task, gate, root, state)


def predecessor(config, gate, mode):
    if mode != "producer":
        return
    # Get the exact, original sequence set from the four SHA-bound rank manifests.
    original = set()
    for i in range(4):
        original.update(json.loads((EVIDENCE / f"readback/replay-rank{i}.json").read_bytes()))
    sequences = ["0010", *sorted(original - {"0010"})]
    assert len(sequences) == 46
    index = sequences.index(config["sid"])
    if index == 0:
        assert config.get("previous_cleanup") is None
        return
    previous = config["previous_cleanup"]
    act, _ = gate.registered(previous["task_id"], previous["entry_sha256"], "cleanup",
                             previous["receipt_sha256"])
    assert act["task"] == previous["task_id"] and act["sequence_id"] == sequences[index - 1]
    assert act["removed"] == ["audit.jsonl", "predictions.jsonl", "sequence-00.sqlite"] and act["completed"] is True


def unpack_small(archive, destination, max_bytes):
    found = {}
    total = 0
    with tarfile.open(archive, "r:gz") as stream:
        for info in stream:
            name = info.name
            parts = Path(name).parts
            assert parts and not name.startswith("/") and ".." not in parts and name == Path(name).as_posix()
            assert info.isfile() and not info.issparse() and name not in found and info.size <= max_bytes
            total += info.size
            assert total <= max_bytes
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            size = 0
            with stream.extractfile(info) as src, path.open("xb") as dest:
                for chunk in iter(lambda: src.read(1024**2), b""):
                    h.update(chunk)
                    size += len(chunk)
                    dest.write(chunk)
            assert size == info.size
            found[name] = {"path": name, "bytes": size, "sha256": h.hexdigest()}
    return found


def proof_check(gate, storage, config, temp, *, rehash_files):
    """Independently validate all retained archive bytes and current native/duplicate identities."""
    sid = config["sid"]
    binding = config["producer"]
    task = current(binding["task_id"], binding["entry_sha256"], gate)
    state, _ = gate.registered(task.id, binding["entry_sha256"], "numeric-run.json", binding["receipt_sha256"])
    assert task.name == title("producer", sid)
    assert state["task"] == task.id and state["sequence_id"] == sid and state["source_task"] == SOURCE
    assert state["failure"] is None and type(state["actual_exit"]) is int and state["actual_exit"] == 0
    assert type(state["preparation_exit"]) is int and state["preparation_exit"] == 0
    gate.verify_preparation(state["gpu_preparation"])
    assert state["accepted"] is state["full46_accepted"] is False
    evidence = download(task, "sequence-evidence", temp / "retained.tar.gz", state["evidence_sha256"],
                        config["evidence_limit_bytes"])
    members = temp / "members"
    members.mkdir()
    found = unpack_small(temp / "retained.tar.gz", members, config["evidence_limit_bytes"])
    plan_name, manifest_name = sid + "/cleanup-plan.json", sid + "/evidence-manifest.json"
    left = lambda name: json.loads((members / name).read_bytes())
    assert found[plan_name]["sha256"] == state["plan_sha256"]
    assert found[manifest_name]["sha256"] == state["manifest_sha256"]
    plan = left(plan_name)
    manifest = left(manifest_name)
    original = directory(sid)
    native, files, events, factors, model = expected(gate, sid)
    assert plan["task_id"] == manifest["task_id"] == task.id and plan["sequence_id"] == manifest["sequence_id"] == sid
    assert plan["schema"] == "teacher2027-lowdisk-cleanup-plan-v1" and manifest["schema"] == "teacher2027-retained-evidence-v1"
    assert plan["original_files"] == files and plan["expected_events"] == events and plan["expected_factors"] == factors
    assert plan["expected_model_sha256"] == model and plan["evidence_manifest_sha256"] == found[manifest_name]["sha256"]
    assert plan["attempt_root"] == str(original) and plan["sequence_dir"] == str(original / sid)
    assert plan["native_dir"] == str(native) and plan["report_path"] == str(original / (sid + "-independent.json"))
    assert plan["protected_originals_retained"] is plan["cleanup_requires_independent_registered_readback"] is True
    submitted = manifest["members"] + [found[plan_name], found[manifest_name]]
    assert len(submitted) == len(found) and {row["path"]: row for row in submitted} == found
    assert left("full-source.json") == {"sequence_id": sid, "original_files": files, "events": events,
                                        "factors": factors, "model": model, "handoff_sha256": HIST}
    for name in ("numeric.stdout", "numeric.stderr", "prep.stdout", "prep.stderr"):
        row = found[name]
        assert state["logs"][name] == {"bytes": row["bytes"], "sha256": row["sha256"]}
    assert {_["name"] for _ in plan["derived"]} == set(storage.DERIVED_TO_ORIGINAL) and len(plan["derived"]) == 3
    stages = left(sid + "-independent.json")
    assert found[sid + "-independent.json"]["sha256"] == state["report_sha256"] == plan["report_sha256"]
    collected = left(sid + "/receipt.json")
    storage._validate_report(stages, collected, left(sid + "/collection-binding.json"), sid, events, factors, model,
                             files["sequence-0.sqlite"]["sha256"])
    child = left(sid + "/child-exit.json")
    assert child["task_id"] == task.id and child["sequence_id"] == sid
    assert type(child["returncode"]) is int and child["returncode"] == state["actual_exit"]
    assert child["open_payload_descriptors_absent"] is child["process_group_empty"] is True
    assert {k: v for k, v in child.items() if k not in ("task_id", "sequence_id")} == plan["child"]
    assert original.resolve(strict=True) == original and (original / sid).resolve(strict=True) == original / sid
    assert [original.stat().st_dev, original.stat().st_ino] == [plan["attempt_root_stat"][k] for k in ("dev","ino")]
    assert [(original / sid).stat().st_dev, (original / sid).stat().st_ino] == plan["sequence_dir_inode"]
    for name, row in found.items():
        path = storage._under(original / name, original)
        assert path.stat().st_size == row["bytes"] and gate.file_sha(path) == row["sha256"]
    for name, spec in files.items():
        path = storage._under(native / name, native)
        if rehash_files:
            actual = storage._file(path)
            assert (actual["bytes"], actual["sha256"]) == (spec["bytes"], spec["sha256"])
    for row in plan["derived"]:
        name = row["name"]
        path, source = original / sid / name, native / storage.DERIVED_TO_ORIGINAL[name]
        assert row["relative_path"] == sid + "/" + name and row["original_path"] == str(source)
        assert row["original_name"] == source.name and row["bytes"] == files[source.name]["bytes"]
        assert row["sha256"] == files[source.name]["sha256"] == collected["files"][name]
        assert storage._stat(path.lstat()) == row["stat"] and storage._stat(source.lstat()) == row["original_stat"]
        assert stat.S_ISREG(path.lstat().st_mode) and row["stat"]["nlink"] == 1 and not path.samefile(source)
        if rehash_files:
            assert storage._file(path)["sha256"] == row["sha256"]
    return sorted(found.values(), key=lambda item: item["path"]), evidence, plan, state


def reader(task, gate, storage, config, root):
    sid = config["sid"]
    src = directory(sid)
    assert src.resolve(strict=True) == src and os.statvfs(src).f_flag & os.ST_RDONLY
    base(gate, config)
    with tempfile.TemporaryDirectory(dir=root) as staging_dir:
        staging = Path(staging_dir)
        members, artifact, plan, state = proof_check(gate, storage, config, staging, rehash_files=True)
        ack = {"schema": "teacher2027-evidence-readback-ack-v1", "reader_task_id": task.id,
               "reader_entry_sha256": sha(task.data.script.diff.encode()), "reader_exit_code": 0,
               "producer_task_id": config["producer"]["task_id"], "sequence_id": sid, "artifact": artifact,
               "complete_eof": True, "registered_sha256_verified": True, "all_members_sha256_verified": True,
               "sequence_validation_passed": True, "cleanup_plan_sha256": state["plan_sha256"],
               "evidence_manifest_sha256": plan["evidence_manifest_sha256"], "members": members,
               "all_current_native_members_hashed": True, "all_derived_payloads_independently_hashed": True}
        gate.dump(root / "ack.json", ack)
        publish(task, "ack", root / "ack.json")
        # The registered report allows the final checker to obtain per-SID bytes without decoding the archive again.
        publish(task, "independent", staging / "members" / (sid + "-independent.json"))
        publish(task, "child-exit", staging / "members" / sid / "child-exit.json")
        task.flush(wait_for_uploads=True)


def no_open_payloads(paths):
    wanted = {(p.stat().st_dev, p.stat().st_ino) for p in paths}
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            for link in (process / "fd").iterdir():
                try:
                    value = link.stat()
                except FileNotFoundError:
                    continue
                assert (value.st_dev, value.st_ino) not in wanted, "active open payload"
        except FileNotFoundError:
            continue


def cleanup(task, gate, storage, config, root):
    sid = config["sid"]
    base(gate, config)
    spec = config["reader"]
    producer = config["producer"]
    read_task = current(spec["task_id"], spec["entry_sha256"], gate)
    assert read_task.id != producer["task_id"] and read_task.name == title("reader", sid)
    assert len({task.id, read_task.id, producer["task_id"]}) == 3
    download(read_task, "ack", root / "ack.json", spec["receipt_sha256"], 2**20)
    ack = json.loads((root / "ack.json").read_bytes())
    authority = storage.verify_clearml_ack_authority(ack_path=root / "ack.json", expected_reader_task_id=read_task.id,
        expected_reader_entry_sha256=spec["entry_sha256"], ack_artifact_key="ack", expected_producer_task_id=producer["task_id"])
    assert authority.ack_sha256 == spec["receipt_sha256"]
    assert ack["schema"] == "teacher2027-evidence-readback-ack-v1" and ack["sequence_id"] == sid
    assert type(ack["reader_exit_code"]) is int and ack["reader_exit_code"] == 0
    assert all(ack[k] is True for k in ("sequence_validation_passed", "all_current_native_members_hashed",
        "all_derived_payloads_independently_hashed", "complete_eof", "registered_sha256_verified","all_members_sha256_verified"))
    with tempfile.TemporaryDirectory(dir=root) as working:
        members, artifact, plan, state = proof_check(gate, storage, config, Path(working), rehash_files=False)
    assert sorted(ack["members"], key=lambda r:r["path"]) == members and ack["artifact"] == artifact
    assert authority.registered_evidence == artifact and ack["cleanup_plan_sha256"] == state["plan_sha256"]
    assert ack["evidence_manifest_sha256"] == state["manifest_sha256"]
    owner = directory(sid)
    assert not (os.statvfs(owner).f_flag & os.ST_RDONLY)
    targets = sorted(plan["derived"], key=lambda r:r["name"])
    no_open_payloads([owner / row["relative_path"] for row in targets])
    # Producer and reader are now both complete. Only the three inode-stable, byte-identical
    # duplicates authorized by their registered evidence can be unlinked through this directory fd.
    fd = os.open(owner / sid, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    removed = []
    try:
        assert list((os.fstat(fd).st_dev, os.fstat(fd).st_ino)) == plan["sequence_dir_inode"]
        for row in targets:
            assert storage._stat(os.stat(row["name"], dir_fd=fd, follow_symlinks=False)) == row["stat"]
            assert storage._stat(Path(row["original_path"]).lstat()) == row["original_stat"]
        with (root / "cleanup-ledger.jsonl").open("x") as ledger:
            for row in targets:
                assert storage._stat(os.stat(row["name"], dir_fd=fd, follow_symlinks=False)) == row["stat"]
                assert storage._stat(Path(row["original_path"]).lstat()) == row["original_stat"]
                os.unlink(row["name"], dir_fd=fd)
                os.fsync(fd)
                removed.append(row["name"])
                ledger.write(json.dumps({"removed":row["name"],"stat":row["stat"],"sha256":row["sha256"]})+"\n")
                ledger.flush()
                os.fsync(ledger.fileno())
    finally:
        os.close(fd)
    result = {"task":task.id,"sequence_id":sid,"producer_task_id":producer["task_id"],"reader_task_id":read_task.id,
              "ack_sha256":authority.ack_sha256,"plan_sha256":state["plan_sha256"],"removed":removed,"completed":True}
    gate.dump(root / "cleanup.json", result)
    publish(task,"cleanup",root / "cleanup.json")
    publish(task,"ledger",root / "cleanup-ledger.jsonl")
    task.flush(wait_for_uploads=True)


def main():
    from clearml import Task
    config = CONFIG
    gate, storage = modules()
    mode, sid = config["mode"], config["sid"]
    assert mode in {"producer","reader","cleanup"} and sid in storage.SEQUENCES
    assert type(config["reserve_bytes"]) is int and storage.MIN_RESERVE <= config["reserve_bytes"] <= storage.MAX_RESERVE
    assert type(config["evidence_limit_bytes"]) is int and 0 < config["evidence_limit_bytes"] <= 1024**3
    name = title(mode, sid)
    task = Task.init(project_name=gate.PROJECT, task_name=name, reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False, output_uri="http://10.100.34.118:8081")
    task.reload()
    assert task.id == os.environ["CLEARML_TASK_ID"] and task.name == name and task.data.last_worker == gate.WORKER
    container = task.data.to_dict()["container"]
    assert container["image"] == gate.IMAGE and container["arguments"] == mounts(gate, mode, sid)
    assert gate.file_sha(Path(__file__)) == sha(task.data.script.diff.encode())
    root = directory(sid, mode)
    root.mkdir(mode=0o755)
    root.chmod(0o755)
    {"producer":producer, "reader":reader,"cleanup":cleanup}[mode](task, gate, storage, config, root)
    task.close()


if __name__ == "__main__":
    main()
