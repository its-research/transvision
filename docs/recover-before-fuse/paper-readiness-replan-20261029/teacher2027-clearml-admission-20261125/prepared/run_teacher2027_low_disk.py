"""Candidate serial teacher2027 supervisor with independently acknowledged cleanup.

This is an orchestration candidate, not a replacement frozen oracle or an
admission receipt. Real metadata/isolation admission and the external ClearML
reader are not supplied by this file. Missing gates reject numerical startup;
missing reader acknowledgement retains the payload and blocks the next sequence.
Frozen recovered sources are imported only after their exact hashes are checked.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid


TASK = "ee2b5167a542488e91292b7c68c47b8c"
RECIPE = "c0fa98c8f4ddeaf9581cbc5404ad6422335136331999ee0e856b3ec8621e77d9"
FROZEN = Path("/Volumes/Data/test/recover-before-fuse")
COLLECTOR_DIR = FROZEN / "source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005"
RECOVERED = Path(__file__).resolve().parent.parent / "recovered-sources"
SOURCE_PINS = {
    "single_sequence_stage_helper_reused_oracle.py": "da3dfc4b9426a0fb052ded76b8f05e067df21066975330d211d997f16b2c18dd",
    "verify_native_against_final_readback.py": "d7cb833bd0c031f93aeb1aa147dbe69315cec90ca03124de5923b8339bd3aea0",
    "verify_completed_acceptance.py": "61f5cd19f71a225c6c8e54ca51874f41b3354d1fc1c07285d8a25f237045c047",
    "run_final_native_sequence_acceptance_prepared.py": "f0820b81675f7b029bd98f5cc42e393eebb0b6a717839281a25bd1819679752b",
}
COLLECTOR_SHA = "6186a90746ee0439a7a4815fa0747fc7b322b607b8bc9bd990045fb542f0ec98"
ACCEPTOR_SHA = "12157ddf3ee7abb5d6f2f66843cbc431a5eabb267dbc276fd28ef76cab95bb67"
SMALL_LIMIT = 64 * 1024**2


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_json(path, expected_sha=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "missing/nonregular evidence: " + str(path))
    before = path.stat()
    require(before.st_size <= SMALL_LIMIT, "small evidence exceeds limit")
    raw = path.read_bytes()
    after = path.stat()
    require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            "evidence changed while reading")
    require(len(raw) == before.st_size, "evidence truncated")
    if expected_sha is not None:
        require(hashlib.sha256(raw).hexdigest() == expected_sha, "evidence SHA mismatch: " + str(path))
    return json.loads(raw)


def write_once(path, value):
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False).encode() + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def module(path, name, expected_sha=None):
    if expected_sha is not None:
        require(sha(path) == expected_sha, "frozen source differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def runtime_modules():
    for name, digest in SOURCE_PINS.items():
        require(sha(RECOVERED / name) == digest, "recovered source changed: " + name)
    helper = module(RECOVERED / "single_sequence_stage_helper_reused_oracle.py", "low_disk_frozen_helper")
    native = module(RECOVERED / "verify_native_against_final_readback.py", "low_disk_frozen_native")
    checker = module(RECOVERED / "verify_completed_acceptance.py", "low_disk_frozen_checker")
    require(sha(COLLECTOR_DIR / "collect_final_refit_capacity_teacher.py") == COLLECTOR_SHA,
            "frozen collector changed")
    require(sha(COLLECTOR_DIR / "accept_final_refit_capacity_teacher.py") == ACCEPTOR_SHA,
            "frozen acceptor changed")
    sys.path.insert(0, str(COLLECTOR_DIR))
    try:
        import collect_final_refit_capacity_teacher as collector
        import accept_final_refit_capacity_teacher as acceptor
    finally:
        sys.path.pop(0)
    require(Path(collector.__file__).resolve() == COLLECTOR_DIR / "collect_final_refit_capacity_teacher.py",
            "ambient collector module rejected")
    require(Path(acceptor.__file__).resolve() == COLLECTOR_DIR / "accept_final_refit_capacity_teacher.py",
            "ambient acceptor module rejected")
    return helper, native, checker, collector, acceptor


def check_runtime_gates(args):
    """Consume externally pinned proofs; never generate a passing proof here."""
    require(sys.platform == "linux" and not sys.flags.optimize, "Linux Python assertions must be enabled")
    require(re.fullmatch(r"[a-f0-9]{32}", args.task_id) is not None, "invalid ClearML task id")
    require(os.environ.get("CLEARML_TASK_ID") == args.task_id, "exact ClearML execution required")
    require(sha(__file__) == args.runner_sha256, "candidate runner source changed")
    metadata = read_json(args.metadata_gate, args.metadata_gate_sha256)
    isolation = read_json(args.isolation_gate, args.isolation_gate_sha256)
    require(metadata.get("source_task") == TASK and metadata.get("metadata_admission_passed") is True,
            "real metadata admission is missing")
    require(metadata.get("entry_exit_code") == 0, "metadata admission self-report failed")
    capacity = metadata["capacity"]["plan"]
    require(capacity.get("low_disk_runner_sha256") == args.runner_sha256 and
            capacity.get("storage_module_sha256") == sha(Path(__file__).with_name("low_disk_storage.py")),
            "metadata admission does not bind current low-disk implementation")
    require(isolation.get("numeric_stage_admitted") is True, "external numerical isolation is not admitted")
    require(isolation.get("clearml_task_id") == args.task_id and isolation.get("entry_sha256") == args.runner_sha256,
            "external isolation belongs to a different task/entry")
    require(isolation.get("metadata_gate_sha256") == args.metadata_gate_sha256 and
            isolation.get("metadata_task_id") == metadata.get("task_id") and
            isolation.get("metadata_external_exit_code") == 0 and
            isolation.get("metadata_full_readback_verified") is True,
            "metadata outer exit and independent readback are not bound")
    gate_path = Path(__file__).with_name("admit_teacher2027_metadata_once.py")
    require(isolation.get("metadata_checker_sha256") == sha(gate_path), "metadata checker implementation changed")
    require(isolation.get("external_collector_task_id") == args.collector_task_id and
            isolation.get("external_reader_entry_sha256") == args.reader_entry_sha256,
            "external reader identity/code not admitted")
    for name, path in (("source_root", args.production), ("oracle_root", FROZEN), ("output_root", args.output)):
        require(isolation.get(name) == str(path.absolute()), "external isolation path mismatch: " + name)
    for name in ("source_readonly", "oracle_readonly", "output_writable", "network_disabled", "collector_outside_numeric"):
        require(isolation.get(name) is True, "missing external isolation property: " + name)
    expiry = datetime.fromisoformat(isolation["valid_until"].replace("Z", "+00:00"))
    require(expiry.tzinfo is not None and datetime.now(timezone.utc) < expiry, "external admission expired")
    require(isolation.get("numeric_network_namespace") == os.readlink("/proc/self/ns/net"),
            "numeric process is outside the admitted network namespace")
    # Recheck actual mounts, not only booleans in an externally pinned document.
    gate = module(gate_path, "low_disk_current_mount_check", isolation["metadata_checker_sha256"])
    mounts = gate.read_mounts()
    gate.verify_mounts(gate.exact_path(args.production), gate.exact_path(args.output.parent), mounts)
    oracle = gate.containing_mount(FROZEN, mounts)
    require("ro" in oracle["flags"], "frozen oracle is writable in numeric namespace")
    incoming = gate.containing_mount(gate.exact_path(args.ack_dir), mounts)
    require("ro" in incoming["flags"] and isolation.get("ack_root") == str(args.ack_dir.absolute()),
            "independent acknowledgement input needs an admitted read-only mount")
    return metadata, isolation


def load_context(args):
    """The original prepared runner's full46 source/input binding, unchanged in scope."""
    helper, native_check, checker, collector, acceptor = runtime_modules()
    plan = read_json(args.plan)
    require(hashlib.sha256(canonical(plan)).hexdigest() == RECIPE, "original recipe changed")
    require(plan["seed"] == 2027 and plan["world_size"] == 4, "original seed/world changed")

    def checked(path, spec):
        require(path.stat().st_size == spec["bytes"] and sha(path) == spec["sha256"], "original input mismatch")
        return path

    envelope = read_json(checked(args.inputs / "events.json", plan["events"]))
    groups = defaultdict(list)
    for event in envelope["events"]:
        groups[event["sequence_id"]].append(event)
    require(len(groups) == 46 and len(envelope["events"]) == 7445 and
            groups.keys() == envelope["origin_us_by_sequence"].keys(), "original full event coverage changed")
    owners = {sid: index % 4 for index, sid in enumerate(sorted(groups))}
    coverage = native_check.load_coverage(args.readback, owners, args.summary_sha, dict(enumerate(args.rank_shas)))
    receipt = read_json(args.readback / "receipt.json", args.receipt_sha)
    manifest = read_json(args.readback / "exclusive-source-manifest.json", args.manifest_sha)
    for a, b in (("patches", "exclusive_patches"), ("configuration", "configuration"),
                 ("original_source", "source"), ("bootstrap_sha256", "bootstrap_sha256"),
                 ("source_replacements", "source_replacements"),
                 ("CPU_capacity_candidate_admission", "CPU_capacity_candidate_admission")):
        require(manifest[a] == plan[b], "original source binding changed: " + a)
    factors = defaultdict(list)
    for spec in plan["forward_outputs"]:
        path = checked(args.inputs / (spec["key"] + ".jsonl"), spec)
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                sid = row["sequence_id"]
                require(sid in groups and row["row"] == len(factors[sid]), "factor source row mismatch")
                factors[sid].append(row)
    require(factors.keys() == groups.keys() and sum(map(len, factors.values())) == 225177,
            "original full factor coverage changed")
    checkpoint = FROZEN / "artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint"
    checked(checkpoint, plan["checkpoint"])
    collector.validate_rank_report(receipt, TASK, plan, sorted(groups), groups)
    binding = {"task_id": TASK, "recipe_sha256": RECIPE, "seed": 2027,
               "original_event_asset": plan["events"], "original_plan": plan,
               "checkpoint_sha256": plan["checkpoint"]["sha256"],
               "final_model_sha256": plan["final_refit_model_sha256"],
               "expected_runtime_sources": collector.runtime_sources(plan), "GT_read": False, "test_read": False}
    # Verify original final-handoff and prerequisite joins before spending numerical work.
    handoff = read_json(args.readback.parent / "final-oracle-handoff.json", args.handoff_sha256)
    require(handoff["task_id"] == TASK, "handoff source mismatch")
    pins = {"summary.json": args.summary_sha, "receipt.json": args.receipt_sha,
            "exclusive-source-manifest.json": args.manifest_sha,
            **{f"replay-rank{i}.json": digest for i, digest in enumerate(args.rank_shas)}}
    require(all(handoff["readback_files_sha256"][name] == digest for name, digest in pins.items()),
            "handoff/readback mismatch")
    prerequisite = read_json(args.prerequisite)
    require(prerequisite["main_acceptance_sha256"] == plan["final_main_registered_acceptance_sha256"] and
            prerequisite["main_byte_evidence_sha256"] == plan["final_main_composed_byte_evidence_sha256"] and
            prerequisite["main_prerequisite_publication"] == plan["final_main_prerequisite_artifact"],
            "original main prerequisite mismatch")
    return dict(helper=helper, native_check=native_check, checker=checker, collector=collector, acceptor=acceptor,
                plan=plan, groups=dict(groups), factors=dict(factors), envelope=envelope, owners=owners,
                coverage=coverage, checkpoint=checkpoint, binding=binding, handoff_pins=pins,
                prerequisite_sha=sha(args.prerequisite))


def child(args):
    check_runtime_gates(args)
    require(os.getppid() == args.parent_pid and os.getsid(0) == os.getpid(), "supervised sequence child required")
    claim = read_json(args.output / "attempt.json")
    require(claim["task_id"] == args.task_id and claim["attempt_nonce"] == args.attempt_nonce and
            claim["supervisor_pid"] == args.parent_pid and claim.get("external_collector_adapter_ready") is True,
            "sequence belongs to another supervisor attempt or unintegrated collector")
    context = load_context(args)
    sid = args.child_sequence
    require(sid in context["groups"], "sequence outside original46")
    require(not (args.output / sid).exists() and not (args.output / (sid + "-independent.json")).exists(),
            "existing sequence output cannot be restarted")
    native = context["native_check"].verify_native(args.production, context["owners"][sid], sid, context["coverage"][sid])

    def progress(event):
        print(json.dumps(dict(event, sequence_id=sid)), flush=True)

    result = context["helper"].run_sequence_checks(
        context["collector"], context["acceptor"], sid, native, context["groups"][sid], context["binding"],
        context["factors"][sid], context["envelope"]["origin_us_by_sequence"][sid], context["checkpoint"],
        args.output / sid, progress)
    collected = read_json(args.output / sid / "collection-binding.json")
    require(result["independent_report"]["targets"]["labels"] == collected["labels"], "target label count mismatch")
    write_once(args.output / (sid + "-independent.json"), result)
    print(json.dumps({"sequence_id": sid, "numeric_child_report_written": True,
                      "full46_accepted": False}), flush=True)


def wait_for_ack(args, sid):
    ack = args.ack_dir / (sid + ".json")
    announced = False
    deadline = time.monotonic() + args.ack_timeout_seconds
    while not ack.is_file():
        if not announced:
            print(json.dumps({"sequence_id": sid, "state": "awaiting_independent_ClearML_reader_ack",
                              "payload_retained": True, "next_sequence_started": False}), flush=True)
            announced = True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("independent reader acknowledgement timed out; retain payload, do not restart numeric work")
        time.sleep(min(args.ack_poll_seconds, remaining))
    require(not ack.is_symlink(), "unsafe reader acknowledgement")
    return ack


def budget_snapshot(output, capacity):
    """Bound allocated scratch and all retained small evidence without reading data."""
    output = Path(output)
    evidence, scratch = 0, 0
    for path in output.rglob("*"):
        require(not path.is_symlink(), "unexpected output symlink")
        if not path.is_file():
            continue
        relative = path.relative_to(output)
        if len(relative.parts) == 2 and relative.parts[0] in capacity["payload_bytes_by_sequence"] and \
                relative.name in {"sequence-00.sqlite", "audit.jsonl", "predictions.jsonl"}:
            continue
        allocated = path.stat().st_blocks * 512
        if relative.parts[0] == "scratch":
            scratch += allocated
        else:
            evidence += allocated
    budget = capacity["reserve_budget"]
    require(evidence <= budget["logs_and_final_evidence"], "retained log/evidence budget exceeded; preserve and stop")
    require(scratch <= budget["scratch"], "scratch budget exceeded; preserve and stop")
    return {"evidence_allocated_bytes": evidence, "scratch_allocated_bytes": scratch}


def stop_child(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def wait_child(process, output, capacity):
    while process.poll() is None:
        budget_snapshot(output, capacity)
        time.sleep(0.25)
    code = process.wait()
    budget_snapshot(output, capacity)
    return code


def require_collector_adapter(adapter, args):
    """No JSON/CLI switch can substitute for the missing controlled integration."""
    require(adapter is not None,
            "external ClearML collector/isolated-child integration is pending; numerical startup prohibited")
    # A future reviewed outer controller must supply this in-process capability,
    # including a controlled child boundary and live registration verification.
    # The standalone CLI deliberately supplies none. It cannot obtain authority
    # by trusting a file in the incoming acknowledgement directory.
    require(all(callable(getattr(adapter, name, None)) for name in ("preflight", "verify_ack", "reader_identity")),
            "external collector adapter is incomplete")
    adapter.preflight(args)


def reader_map(adapter, sequences, args, isolation):
    """A completed reader is per sequence, never a single long-lived reader task."""
    result = {}
    for sid in sorted(sequences):
        identity = adapter.reader_identity(sid)
        require(type(identity) is dict and set(identity) == {"task_id", "entry_sha256"}, "reader identity schema")
        require(re.fullmatch(r"[a-f0-9]{32}", identity["task_id"]) is not None and
                identity["task_id"] not in {args.task_id, args.collector_task_id}, "reader must be an independent task")
        require(identity["entry_sha256"] == args.reader_entry_sha256, "reader source differs from admitted source")
        result[sid] = identity
    require(len({row["task_id"] for row in result.values()}) == len(result), "each sequence needs its own completed reader")
    require(hashlib.sha256(canonical(result)).hexdigest() == isolation.get("external_reader_mapping_sha256"),
            "per-sequence reader mapping is not externally pinned")
    return result


def supervisor(args, original_argv, *, collector_adapter=None):
    _, isolation = check_runtime_gates(args)
    require_collector_adapter(collector_adapter, args)
    context = load_context(args)
    storage = module(Path(__file__).with_name("low_disk_storage.py"), "low_disk_storage")
    readers = reader_map(collector_adapter, context["groups"], args, isolation)
    # Conservatively retain both oracle forms until verified staging evidence is
    # explicitly wired into this supervisor; never assume zero pending bytes.
    capacity = storage.make_capacity_plan(context["coverage"], concurrency=1,
                                         source_pending_bytes=0, reserve_bytes=args.reserve_bytes)
    fs = os.statvfs(args.output.parent)
    require(fs.f_bavail * fs.f_frsize >= capacity["required_additional_bytes"], "full serial working-set admission failed")
    require(not args.output.exists(), "attempt output already exists; no restart or automatic retry")
    args.output.mkdir()
    nonce = uuid.uuid4().hex
    write_once(args.output / "attempt.json", {"task_id": args.task_id, "source_task": TASK,
               "recipe_sha256": RECIPE, "runner_sha256": args.runner_sha256, "attempt_nonce": nonce,
               "supervisor_pid": os.getpid(), "started_epoch": time.time(), "concurrency": 1,
               "numeric_isolation_gate_sha256": args.isolation_gate_sha256,
               "metadata_gate_sha256": args.metadata_gate_sha256,
               "automatic_retry": False, "external_collector_task_id": args.collector_task_id,
               "external_reader_mapping": readers,
               "external_collector_adapter_ready": True,
               "candidate_orchestration_only": True})
    write_once(args.output / "capacity-plan.json", capacity)
    (args.output / "runtime").mkdir()
    (args.output / "scratch").mkdir()
    rows, labels = [], 0
    active = None
    try:
        for sid in sorted(context["groups"]):
            check_runtime_gates(args)
            fs = os.statvfs(args.output)
            launch = storage.check_launch_capacity(capacity, sequences=[sid], free_bytes=fs.f_bavail * fs.f_frsize)
            budget_snapshot(args.output, capacity)
            command = [sys.executable, str(Path(__file__).resolve()), *original_argv,
                       "--child-sequence", sid, "--parent-pid", str(os.getpid()), "--attempt-nonce", nonce]
            started = time.time()
            runtime = args.output / "runtime" / sid
            runtime.mkdir()
            scratch = args.output / "scratch" / sid
            scratch.mkdir()
            write_once(runtime / "launch-capacity.json", launch)
            stdout_path, stderr_path = runtime / "numeric.stdout", runtime / "numeric.stderr"
            environment = dict(os.environ, TMPDIR=str(scratch), PYTHONDONTWRITEBYTECODE="1")
            with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
                active = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True, env=environment)
                storage.track_child(active, task_id=args.task_id, sequence_id=sid)
                code = wait_child(active, args.output, capacity)
                stdout.flush(); os.fsync(stdout.fileno())
                stderr.flush(); os.fsync(stderr.fileno())
            exit_path = runtime / "process-exit.json"
            write_once(exit_path, {"task_id": args.task_id, "sequence_id": sid, "child_pid": active.pid,
                       "returncode": code, "started_epoch": started, "finished_epoch": time.time(),
                       "observed_by_supervisor_pid": os.getpid(), "runner_sha256": args.runner_sha256,
                       "stdout_sha256": sha(stdout_path), "stderr_sha256": sha(stderr_path),
                       "actual_subprocess_wait": True, "automatic_retry": False})
            require(code == 0, "numerical child failed; all payload/evidence retained: " + sid)
            report_path = args.output / (sid + "-independent.json")
            native_dir = args.production / ("rank-" + str(context["owners"][sid])) / sid
            sequence_dir = args.output / sid
            evidence_files = [report_path, exit_path, stdout_path, stderr_path,
                              args.output / "attempt.json", args.output / "capacity-plan.json",
                              runtime / "launch-capacity.json"]
            evidence_files.extend(path for path in sorted(sequence_dir.iterdir())
                                  if path.name not in {"sequence-00.sqlite", "audit.jsonl", "predictions.jsonl"})
            descriptor = storage.prepare_cleanup_plan(
                task_id=args.task_id, sequence_id=sid, attempt_root=args.output, sequence_dir=sequence_dir,
                native_dir=native_dir, native_files=context["coverage"][sid], process=active,
                report_path=report_path, expected_events=len(context["groups"][sid]),
                expected_factors=len(context["factors"][sid]),
                expected_model_sha256=context["plan"]["final_refit_model_sha256"], evidence_files=evidence_files,
                log_files=[stdout_path, stderr_path])
            # The unimplemented outer adapter must publish exactly these members,
            # verify actual current ClearML registrations and obtain a live
            # in-memory authority. A local ACK plus claimed SHA is insufficient.
            ack_path = wait_for_ack(args, sid)
            authority = collector_adapter.verify_ack(storage, descriptor, ack_path, args)
            storage.cleanup_after_ack(
                descriptor["plan_path"], ack_path, expected_reader_task_id=readers[sid]["task_id"],
                expected_reader_entry_sha256=readers[sid]["entry_sha256"],
                expected_ack_sha256=authority.ack_sha256, registered_evidence=authority.registered_evidence,
                process=active, registration_authority=authority)
            report = read_json(report_path)
            labels += report["independent_report"]["targets"]["labels"]
            rows.append({"sequence_id": sid, "sha256": sha(report_path), "events": len(context["groups"][sid]),
                         "factors": report["factor_report"]["rows"]})
            active = None
            print(json.dumps({"sequence_id": sid, "independently_read_back_and_compacted": True,
                              "completed_sequences": len(rows), "total_sequences": 46}), flush=True)
        require(len(rows) == 46 and sum(r["events"] for r in rows) == 7445 and
                sum(r["factors"] for r in rows) == 225177, "final original coverage mismatch")
        require(sha(args.readback / "receipt.json") == args.receipt_sha and
                sha(args.readback / "exclusive-source-manifest.json") == args.manifest_sha and
                sha(context["checkpoint"]) == context["plan"]["checkpoint"]["sha256"], "source changed at completion")
        write_once(args.output / "summary.json", {
            "production_task": TASK, "production_recipe_sha256": RECIPE,
            "readback_summary_sha256": args.summary_sha, "readback_rank_sha256": args.rank_shas,
            "producer_receipt_sha256": args.receipt_sha, "source_manifest_sha256": args.manifest_sha,
            "events": 7445, "factor_rows": 225177, "labels": labels,
            "sequence_reports": rows, "all_sequence_oracles_passed": True})
        command = [sys.executable, str(RECOVERED / "verify_completed_acceptance.py"),
                   "--output", str(args.output), "--handoff", str(args.readback), "--plan", str(args.plan),
                   "--prerequisite", str(args.prerequisite), "--inputs", str(args.inputs),
                   "--handoff-sha256", args.handoff_sha256]
        with (args.output / "final-verifier-stdout.log").open("xb") as stdout, \
                (args.output / "final-verifier-stderr.log").open("xb") as stderr:
            final = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
        write_once(args.output / "final-verifier-exit.json", {"returncode": final.returncode,
                   "actual_subprocess_wait": True, "frozen_checker_sha256": SOURCE_PINS["verify_completed_acceptance.py"],
                   "sequence_reports": 46, "final_independent_ClearML_readback_pending": True,
                   "qualified_index_updated": False})
        require(final.returncode == 0, "frozen final report-set verifier failed")
    except BaseException as exc:
        # Never leave an unsupervised numerical child running after supervisor cancellation.
        stop_child(active)
        if active is not None:
            final_exit = args.output / "runtime" / sid / "process-exit.json"
            if not final_exit.exists():
                write_once(final_exit, {"task_id": args.task_id, "sequence_id": sid, "child_pid": active.pid,
                           "returncode": active.wait(), "actual_subprocess_wait": True,
                           "supervisor_interrupted": True, "finished_epoch": time.time(),
                           "stdout_sha256": sha(stdout_path), "stderr_sha256": sha(stderr_path)})
        write_once(args.output / "supervisor-failure.json", {"type": type(exc).__name__, "message": str(exc),
                   "finished_epoch": time.time(), "completed_sequences": len(rows), "remaining_payload_retained": True,
                   "automatic_retry": False, "qualified_index_updated": False})
        raise


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "inputs", "readback", "production", "output", "prerequisite", "metadata-gate", "isolation-gate", "ack-dir"):
        ap.add_argument("--" + name, required=True, type=Path)
    for name in ("summary-sha", "receipt-sha", "manifest-sha", "handoff-sha256", "metadata-gate-sha256",
                 "isolation-gate-sha256", "task-id", "runner-sha256", "collector-task-id", "reader-entry-sha256"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--rank-shas", nargs=4, required=True)
    ap.add_argument("--reserve-bytes", type=int, required=True)
    ap.add_argument("--ack-poll-seconds", type=float, default=15)
    ap.add_argument("--ack-timeout-seconds", type=float, default=3600)
    ap.add_argument("--child-sequence", help=argparse.SUPPRESS)
    ap.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--attempt-nonce", help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    require(args.reserve_bytes > 0 and args.ack_poll_seconds >= 1 and args.ack_timeout_seconds > 0,
            "positive reserve and bounded acknowledgement wait required")
    require(args.collector_task_id != args.task_id and re.fullmatch(r"[a-f0-9]{32}", args.collector_task_id) is not None,
            "independent collector task required")
    def interrupted(signum, frame):
        raise InterruptedError("received signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    if args.child_sequence:
        child(args)
    else:
        supervisor(args, argv)


if __name__ == "__main__":
    main()
