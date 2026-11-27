"""Low-retention storage planning and fail-closed derived-payload cleanup.

No network, dispatch, original-input deletion, SQLite, or numerical execution.
The supervisor owns current ClearML registration/source-identity verification.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time

SEQUENCES = tuple("0000 0001 0002 0004 0005 0008 0010 0016 0018 0022 0023 0025 0029 0030 0032 0033 0034 0035 0036 0037 0040 0041 0047 0048 0049 0050 0054 0055 0056 0057 0060 0062 0066 0068 0070 0072 0077 0078 0079 0080 0081 0082 0084 0087 0093 0094".split())
ORIGINAL_NAMES = frozenset(("sequence-0.sqlite", "audit.jsonl", "predictions.jsonl", "plan.json", "receipt.json", "resources.json", "timings.json"))
DERIVED_TO_ORIGINAL = {"sequence-00.sqlite": "sequence-0.sqlite", "audit.jsonl": "audit.jsonl", "predictions.jsonl": "predictions.jsonl"}
SMALL_REQUIRED = frozenset(("receipt.json", "collection-binding.json", "plan.json", "events.json", "timings.json", "resources.json", "native-receipt-00.json", "native-resources-00.json"))
STAGES = ("structure", "causal", "fresh_state", "action", "runtime_raw_cache203_context", "targets")
TARGET_FLAGS = ("all_initial_live_states_and_archived_prefix_counts_reconstructed", "all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed", "all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed", "all_raw_probe_root_support_and_exclusive_mass_verified", "all_18_features_and_signed_targets_independently_recomputed", "all_probe_operations_and_charged_steps_reconstructed")
NATIVE_TOTAL = 651453698617
PAYLOAD_TOTAL = 651450939073
ORACLE_ARCHIVE = 3053823815
ORACLE_EXPANDED = 3199895655
ORACLE_TOTAL = ORACLE_ARCHIVE + ORACLE_EXPANDED
MIN_RESERVE = 64 * 1024**2
MAX_RESERVE = 64 * 1024**3
_CHILDREN = {}
_AUTHORITIES = {}


class StorageRejected(RuntimeError):
    pass


@dataclass(frozen=True)
class LiveClearMLReadbackAuthority:
    """Ephemeral live-registration capability, never a serialized JSON approval."""
    reader_task_id: str
    reader_entry_sha256: str
    ack_sha256: str
    producer_task_id: str
    artifact_json: bytes
    issued_monotonic: float

    @property
    def registered_evidence(self):
        return json.loads(self.artifact_json)


def require(ok, message):
    if not ok:
        raise StorageRejected(message)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _digest(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _task(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{32}", value) is not None


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _stat(st):
    return {name: getattr(st, "st_" + name) for name in ("dev", "ino", "mode", "nlink", "size", "mtime_ns", "ctime_ns")}


def _path(path):
    path = Path(path).absolute()
    require(path.resolve(strict=True) == path, "symlink or noncanonical path")
    require(all(not part.is_symlink() for part in (path, *path.parents)), "symlink ancestor")
    return path


def _under(path, root):
    path, root = _path(path), _path(root)
    require(path != root and path.is_relative_to(root), "path outside attempt root")
    return path


def _file(path, *, max_bytes=None):
    path = _path(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode), "nonregular evidence/payload")
        require(max_bytes is None or before.st_size <= max_bytes, "small evidence exceeds limit")
        h = hashlib.sha256()
        count = 0
        while True:
            block = os.read(fd, 8 * 1024**2)
            if not block:
                break
            count += len(block)
            h.update(block)
        require(count == before.st_size, "incomplete file read")
        require(_stat(before) == _stat(os.fstat(fd)) == _stat(path.lstat()), "file changed during full SHA")
        return {"bytes": count, "sha256": h.hexdigest(), "stat": _stat(before)}
    finally:
        os.close(fd)


def _json(path):
    proof = _file(path, max_bytes=64 * 1024**2)
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == proof["sha256"], "small JSON changed")
    return json.loads(raw), proof


def _new_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_clearml_ack_authority(*, ack_path, expected_reader_task_id,
                                 expected_reader_entry_sha256, ack_artifact_key,
                                 expected_producer_task_id):
    """Run ONLY in the authorized outside network-enabled supervisor.

    Reads live ClearML metadata and fully streams the small registered ACK. Does
    not dispatch, mutate tasks, download the large evidence archive, or delete.
    The independently pinned reader is responsible for that archive's full read.
    No authority is issued from arbitrary local JSON. The reader only validates
    bytes and reports; its completed state and self-reported exit are NOT an OS
    process-exit proof. The numerical child separately needs actual Popen exit0.
    An offline supervisor must stop without this live registration adapter.
    """
    from urllib.parse import urlsplit
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    require(_task(expected_reader_task_id) and _task(expected_producer_task_id) and _digest(expected_reader_entry_sha256), "live authority pins missing")
    require(expected_reader_task_id != expected_producer_task_id, "self-reader forbidden")
    local, proof = _json(ack_path)
    reader = Task.get_task(task_id=expected_reader_task_id)
    reader.reload()
    require(str(reader.status) == "completed" and bool(reader.data.last_worker), "reader actual worker terminal missing")
    require(hashlib.sha256(reader.data.script.diff.encode()).hexdigest() == expected_reader_entry_sha256, "live reader source mismatch")
    artifact = reader.artifacts[ack_artifact_key]
    require(_integer(artifact.size, 1) and artifact.size <= 64*1024**2 and artifact.size == proof["bytes"] and artifact.hash == proof["sha256"], "ACK live registration mismatch")
    original_url = urlsplit(artifact.url)
    target = urlsplit(Session.get_files_server_host())
    allowed = {"10.100.34.118:8081", "10.100.35.118:8081"}
    require(original_url.scheme == target.scheme == "http" and original_url.netloc in allowed and target.netloc in allowed and not target.path, "unapproved ClearML files endpoint")
    url = original_url._replace(netloc=target.netloc).geturl()
    session = Session()
    digest, count = hashlib.sha256(), 0
    with requests.get(url, headers=session.add_auth_headers({"Accept-Encoding": "identity"}), stream=True,
                      allow_redirects=False, timeout=(10, 60)) as response:
        require(response.status_code == 200, "ACK readback HTTP status")
        response.raw.decode_content = False
        while True:
            chunk = response.raw.read(1024**2)
            if not chunk:
                break
            count += len(chunk)
            require(count <= artifact.size, "ACK exceeds registered size")
            digest.update(chunk)
    require((count, digest.hexdigest()) == (artifact.size, artifact.hash), "ACK complete remote SHA/EOF mismatch")
    require(local["reader_task_id"] == expected_reader_task_id and local["reader_entry_sha256"] == expected_reader_entry_sha256 and local["producer_task_id"] == expected_producer_task_id, "ACK live identities mismatch")
    producer = Task.get_task(task_id=expected_producer_task_id)
    producer.reload()
    require(str(producer.status) in ("in_progress", "completed"), "evidence producer not valid/current")
    evidence = producer.artifacts[local["artifact"]["key"]]
    registered = {"producer_task_id": expected_producer_task_id, "key": local["artifact"]["key"],
                  "uri": evidence.url, "bytes": evidence.size, "sha256": evidence.hash}
    require(registered == local["artifact"], "evidence no longer matches live registration")
    reader.reload()
    after = reader.artifacts[ack_artifact_key]
    require(str(reader.status) == "completed" and (after.url, after.size, after.hash) == (artifact.url, artifact.size, artifact.hash), "reader registration changed during readback")
    require(hashlib.sha256(reader.data.script.diff.encode()).hexdigest() == expected_reader_entry_sha256, "reader source changed during readback")
    producer.reload()
    after_evidence = producer.artifacts[registered["key"]]
    require((after_evidence.url, after_evidence.size, after_evidence.hash) == (registered["uri"], registered["bytes"], registered["sha256"]), "evidence registration changed before authority")
    cap = LiveClearMLReadbackAuthority(expected_reader_task_id, expected_reader_entry_sha256, proof["sha256"],
                                      expected_producer_task_id, canonical(registered), time.monotonic())
    _AUTHORITIES[id(cap)] = cap
    return cap


def make_capacity_plan(coverage, *, concurrency=1, oracle_pending_bytes=ORACLE_TOTAL,
                       source_pending_bytes=0, reserve_bytes,
                       expected_native_bytes=NATIVE_TOTAL, expected_payload_bytes=PAYLOAD_TOTAL,
                       groups=None, reserve_budget=None, existing_oracle=None):
    """Use full46 member sizes, never an average; arguments are additional bytes.

    Default oracle accounting keeps both forms conservatively. A reduction needs
    full component records from already verified staging on this same filesystem.
    This pure planner consumes that evidence; the outer gate binds its provenance.
    """
    require(type(coverage) is dict and set(coverage) == set(SEQUENCES), "complete exact46 coverage required")
    require(_integer(concurrency, 1) and concurrency <= 46, "invalid concurrency")
    require(_integer(reserve_bytes, MIN_RESERVE) and reserve_bytes <= MAX_RESERVE, "reserve outside64MiB..64GiB")
    require(_integer(source_pending_bytes) and source_pending_bytes <= NATIVE_TOTAL, "source pending outside original total")
    require(_integer(oracle_pending_bytes) and oracle_pending_bytes <= ORACLE_TOTAL, "invalid oracle pending bytes")
    require(expected_native_bytes == NATIVE_TOTAL and expected_payload_bytes == PAYLOAD_TOTAL, "cannot lower pinned expected totals")
    payload, native = {}, 0
    for sid, files in coverage.items():
        require(type(files) is dict and set(files) == ORIGINAL_NAMES, "exact7 original members required")
        for name, row in files.items():
            require(type(row) is dict and _integer(row.get("bytes")) and _digest(row.get("sha256")), "member bytes/SHA missing or invalid")
            native += row["bytes"]
        payload[sid] = sum(files[name]["bytes"] for name in DERIVED_TO_ORIGINAL.values())
    require(native == NATIVE_TOTAL and sum(payload.values()) == PAYLOAD_TOTAL, "full322 member totals mismatch")
    staged = 0
    for key, row in (existing_oracle or {}).items():
        size = {"archive": ORACLE_ARCHIVE, "expanded": ORACLE_EXPANDED}.get(key)
        require(size is not None and type(row) is dict and row.get("bytes") == size, "invalid existing oracle component")
        require(_integer(row.get("filesystem_device")) and _digest(row.get("verified_staging_receipt_sha256")), "existing allocation needs actual device and verified staging receipt")
        require(row.get("allocated_on_target_filesystem") is True and row.get("full_size_SHA_verified") is True, "unproven existing allocation")
        staged += size
    require(oracle_pending_bytes == ORACLE_TOTAL - staged, "oracle pending reduction lacks full measured staging evidence")
    if reserve_budget is None:
        reserve_budget = {"logs_and_final_evidence": reserve_bytes // 4,
                          "scratch": reserve_bytes // 2,
                          "filesystem_rounding": reserve_bytes - reserve_bytes // 4 - reserve_bytes // 2}
    require(set(reserve_budget) == {"logs_and_final_evidence", "scratch", "filesystem_rounding"}, "reserve budget must enumerate three uses")
    require(all(_integer(v, 1) for v in reserve_budget.values()) and sum(reserve_budget.values()) == reserve_bytes, "reserve budget mismatch")
    normalized = None
    if groups is None:
        peak = sum(sorted(payload.values(), reverse=True)[:concurrency])
        method = "sum_largest_N"
    else:
        require(type(groups) in (list, tuple) and bool(groups), "empty concrete schedule")
        normalized = [list(group) for group in groups]
        seen = []
        for group in normalized:
            require(1 <= len(group) <= concurrency and len(group) == len(set(group)), "group exceeds concurrency/duplicates")
            require(set(group) <= set(SEQUENCES), "unknown sequence in group")
            seen.extend(group)
        require(len(seen) == 46 and set(seen) == set(SEQUENCES), "concrete groups must partition all46 exactly once")
        peak = max(sum(payload[sid] for sid in group) for group in normalized)
        method = "maximum_concrete_group"
    return {"schema": "teacher2027-low-disk-capacity-v1", "sequence_count": 46, "member_count": 322,
            "coverage_sha256": hashlib.sha256(canonical(coverage)).hexdigest(), "native_total_bytes": native,
            "payload_total_bytes": sum(payload.values()), "payload_bytes_by_sequence": dict(sorted(payload.items())),
            "concurrency": concurrency, "groups": normalized, "peak_method": method, "peak_payload_bytes": peak,
            "oracle_pending_bytes": oracle_pending_bytes, "source_pending_bytes": source_pending_bytes,
            "reserve_bytes": reserve_bytes, "reserve_budget": reserve_budget,
            "required_additional_bytes": oracle_pending_bytes + source_pending_bytes + peak + reserve_bytes,
            "existing_oracle": existing_oracle or {}, "full_batch_failure_reserve": False,
            "first_failure_stops_new_work": True, "reserve_is_monitored_budget_not_measured_peak": True}


def check_launch_capacity(plan, *, sequences, active_sequences=(), free_bytes,
                          allocated_active_payload_bytes=0, oracle_pending_bytes=None, source_pending_bytes=None):
    """Admit a concrete launch; completed but unpruned sequences hold their slots.

    allocated_active_payload_bytes must be measured actual allocated occupancy;
    subtract only that existing occupancy from the active payload floor.
    """
    proposed, active = list(sequences), list(active_sequences)
    combined = proposed + active
    require(bool(proposed) and len(combined) == len(set(combined)), "duplicate/already active sequence")
    require(set(combined) <= set(SEQUENCES) and len(combined) <= plan["concurrency"], "launch exceeds concurrency")
    if plan["groups"] is not None:
        require(any(set(combined) <= set(group) for group in plan["groups"]), "launch outside concrete schedule")
    active_floor = sum(plan["payload_bytes_by_sequence"][sid] for sid in active)
    require(_integer(allocated_active_payload_bytes) and allocated_active_payload_bytes <= active_floor, "invalid existing active allocation")
    oracle = plan["oracle_pending_bytes"] if oracle_pending_bytes is None else oracle_pending_bytes
    source = plan["source_pending_bytes"] if source_pending_bytes is None else source_pending_bytes
    require(oracle == plan["oracle_pending_bytes"] and source == plan["source_pending_bytes"], "replan with verified staging proof before reducing pending input")
    required = oracle + source + sum(plan["payload_bytes_by_sequence"][sid] for sid in combined) - allocated_active_payload_bytes + plan["reserve_bytes"]
    require(_integer(free_bytes) and free_bytes >= required, "insufficient current additional capacity")
    return {"sequences": proposed, "active_sequences": active, "required_additional_bytes": required,
            "observed_free_bytes": free_bytes}


def track_child(process, *, task_id, sequence_id):
    """Call immediately after Popen(start_new_session=True), before waiting."""
    require(isinstance(process, subprocess.Popen) and _task(task_id) and sequence_id in SEQUENCES, "invalid child identity")
    require(process.poll() is None, "track child while running, not from a claimed exit receipt")
    require(os.getpgid(process.pid) == process.pid, "numeric child needs its own process group")
    require(id(process) not in _CHILDREN, "child already tracked")
    _CHILDREN[id(process)] = {"process": process, "pid": process.pid, "task_id": task_id,
                              "sequence_id": sequence_id, "tracked_at": time.time()}


def _quiescent(process, task_id, sid, payloads):
    tracked = _CHILDREN.get(id(process))
    require(tracked and tracked["process"] is process and tracked["task_id"] == task_id and tracked["sequence_id"] == sid,
            "untracked or mismatched real child")
    require(process.returncode == 0 and process.poll() == 0, "child has not actually exited0")
    ps = subprocess.run(["ps", "-axo", "pid=,pgid="], check=True, capture_output=True, text=True, timeout=15)
    require(not any(int(row.split()[1]) == process.pid for row in ps.stdout.splitlines() if row.split()), "numeric process-group member still running")
    wanted = {(p.stat().st_dev, p.stat().st_ino) for p in payloads}
    if sys.platform == "linux":
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fds = list((entry / "fd").iterdir())
            except FileNotFoundError:
                continue
            except PermissionError as exc:
                raise StorageRejected("cannot establish open-reader absence") from exc
            for fd in fds:
                try:
                    st = fd.stat()
                except FileNotFoundError:
                    continue
                except PermissionError as exc:
                    raise StorageRejected("cannot inspect descriptor identity") from exc
                require((st.st_dev, st.st_ino) not in wanted, "derived payload still has an open descriptor")
    else:
        binary = shutil.which("lsof") or "/usr/sbin/lsof"
        result = subprocess.run([binary, "-nP", "-Fpn", "--", *map(str, payloads)], capture_output=True, text=True, timeout=30)
        require(result.returncode == 1 and not result.stdout.strip() and not result.stderr.strip(), "open reader or uncertain lsof result")
    return {"pid": process.pid, "returncode": process.returncode, "process_group_empty": True,
            "open_payload_descriptors_absent": True, "tracked_at": tracked["tracked_at"], "observed_at": time.time()}


def _validate_report(report, collected, binding, sid, events, factors, model, native_db_sha):
    require(report["sequence_id"] == sid, "report sequence mismatch")
    factor = report["factor_report"]
    require(factor["rows"] == factors and factor["atol"] == factor["rtol"] == 1e-4, "factor check/tolerance mismatch")
    stages = report["independent_report"]
    require(report["native_database_sha256"] == report["collected_database_sha256"] == stages["database_sha256"] == native_db_sha,
            "native/collected/independent database SHA join")
    require(set(collected["databases"]) == {sid} and collected["databases"][sid] == {"path": "sequence-00.sqlite", "sha256": native_db_sha}, "collected database binding")
    require(collected["completed_sequences"] == [sid] and collected["completed_events"] == events and collected["status"] == "software_replay_completed", "collected scope incomplete")
    require(all(stages[name]["events"] == events for name in STAGES), "missing/incomplete semantic stage")
    require(stages["runtime_raw_cache203_context"]["rows"] == factors and stages["runtime_raw_cache203_context"]["final_model_sha256"] == model, "runtime/model binding")
    require(stages["action"]["capacity_undecided_counted_as_optimal"] is False, "capacity undecided treated as optimal")
    require(all(stages["targets"][name] is True for name in TARGET_FLAGS), "missing independent target assertion")
    labels = stages["targets"]["labels"]
    require(_integer(labels) and labels == binding["labels"], "target-label binding")
    require(binding["new_events_inferred_or_completed"] is False and binding["original_native_receipts_preserved"] is True, "collector provenance missing")


def prepare_cleanup_plan(*, task_id, sequence_id, attempt_root, sequence_dir, native_dir,
                         native_files, process, report_path, expected_events, expected_factors,
                         expected_model_sha256, evidence_files, log_files=None):
    """Full-SHA duplicate proof plus all small evidence, after the real child exits.

    Returns a descriptor with plan_path/hash and required_archive_members. Nothing
    is deleted. Upload these exact members and obtain an independent reader ACK.
    """
    require(_task(task_id) and sequence_id in SEQUENCES, "invalid task/sequence")
    require(_integer(expected_events, 1) and _integer(expected_factors, 1) and _digest(expected_model_sha256), "expected scientific scope missing")
    root, directory, original = _path(attempt_root), _under(sequence_dir, attempt_root), _path(native_dir)
    require(directory.name == sequence_id, "sequence directory must have exact sid name")
    require(not original.is_relative_to(root) and not root.is_relative_to(original), "original/source within cleanup ownership tree")
    require(root.stat().st_uid == os.getuid() and not root.stat().st_mode & 0o022, "attempt root must be owned and not group/world writable")
    require(set(native_files) == ORIGINAL_NAMES, "original7 member contract required")
    require({p.name for p in original.iterdir()} == ORIGINAL_NAMES, "original source names mismatch")
    for row in native_files.values():
        require(_integer(row.get("bytes")) and _digest(row.get("sha256")), "original size/SHA missing")
    payloads = [_under(directory / name, root) for name in DERIVED_TO_ORIGINAL]
    exit_proof = _quiescent(process, task_id, sequence_id, payloads)
    report_path = _under(report_path, root)
    report, report_proof = _json(report_path)
    collected, _ = _json(directory / "receipt.json")
    binding, _ = _json(directory / "collection-binding.json")
    _validate_report(report, collected, binding, sequence_id, expected_events, expected_factors,
                     expected_model_sha256, native_files["sequence-0.sqlite"]["sha256"])
    originals = {}
    for name, expected in native_files.items():
        proof = _file(original / name)
        require((proof["bytes"], proof["sha256"]) == (expected["bytes"], expected["sha256"]), "original full-SHA changed")
        originals[name] = proof
    derived = []
    for name, source_name in DERIVED_TO_ORIGINAL.items():
        proof = _file(directory / name)
        source = originals[source_name]
        require(proof["stat"]["nlink"] == 1 and (proof["stat"]["dev"], proof["stat"]["ino"]) != (source["stat"]["dev"], source["stat"]["ino"]), "derived hardlink/original inode alias")
        require((proof["bytes"], proof["sha256"]) == (source["bytes"], source["sha256"]), "derived differs: retain or separately archive/readback; dedup rejected")
        require(collected["files"][name] == proof["sha256"], "immutable collected receipt payload hash mismatch")
        derived.append({"name": name, "relative_path": str((directory / name).relative_to(root)),
                        "original_path": str(original / source_name), "original_name": source_name,
                        **proof, "original_stat": source["stat"]})
    exit_path = directory / "child-exit.json"
    _new_json(exit_path, dict(exit_proof, task_id=task_id, sequence_id=sequence_id))
    all_files = set()
    for path in directory.rglob("*"):
        require(not path.is_symlink(), "symlink in sequence evidence")
        if path.is_file() and path.name not in DERIVED_TO_ORIGINAL:
            all_files.add(_under(path, root))
    require(SMALL_REQUIRED <= {p.name for p in all_files}, "incomplete collected small evidence")
    for path in evidence_files:
        all_files.add(_under(path, root))
    all_files.add(report_path)
    logs = [Path(p) for p in (log_files or [directory / "numeric.stdout", directory / "numeric.stderr"])]
    require(len(logs) == 2 and len(set(map(str, logs))) == 2, "both complete stdout/stderr required")
    for path in logs:
        all_files.add(_under(path, root))
    entries = []
    for path in sorted(all_files):
        require(path not in payloads, "payload cannot masquerade as small retained evidence")
        proof = _file(path)
        entries.append({"path": str(path.relative_to(root)), "bytes": proof["bytes"], "sha256": proof["sha256"]})
    manifest = {"schema": "teacher2027-retained-evidence-v1", "task_id": task_id, "sequence_id": sequence_id, "members": entries}
    manifest_path = directory / "evidence-manifest.json"
    _new_json(manifest_path, manifest)
    manifest_proof = _file(manifest_path)
    plan = {"schema": "teacher2027-lowdisk-cleanup-plan-v1", "task_id": task_id, "sequence_id": sequence_id,
            "attempt_root": str(root), "sequence_dir": str(directory), "native_dir": str(original),
            "attempt_root_stat": _stat(root.stat()), "sequence_dir_inode": [directory.stat().st_dev, directory.stat().st_ino],
            "child": exit_proof, "report_path": str(report_path), "report_sha256": report_proof["sha256"],
            "expected_events": expected_events, "expected_factors": expected_factors, "expected_model_sha256": expected_model_sha256,
            "original_files": native_files, "derived": derived,
            "evidence_manifest_path": str(manifest_path), "evidence_manifest_sha256": manifest_proof["sha256"],
            "protected_originals_retained": True, "cleanup_requires_independent_registered_readback": True,
            "created_at": time.time()}
    plan_path = directory / "cleanup-plan.json"
    _new_json(plan_path, plan)
    plan_proof = _file(plan_path)
    members = entries + [{"path": str(manifest_path.relative_to(root)), "bytes": manifest_proof["bytes"], "sha256": manifest_proof["sha256"]},
                         {"path": str(plan_path.relative_to(root)), "bytes": plan_proof["bytes"], "sha256": plan_proof["sha256"]}]
    return {"plan_path": str(plan_path), "plan_sha256": plan_proof["sha256"],
            "evidence_manifest_sha256": manifest_proof["sha256"], "required_archive_members": members, "plan": plan}


def cleanup_after_ack(plan_path, ack_path, *, expected_reader_task_id, expected_ack_sha256,
                      expected_reader_entry_sha256, registered_evidence, process,
                      registration_authority=None):
    """Only a current independently registered full-readback ACK releases payloads.

    Caller must have verified reader task completed, its exact entry source, and
    fetched expected_ack_sha256/registered_evidence from live ClearML metadata.
    The module deliberately performs no network calls or inferred approvals.
    """
    require(_task(expected_reader_task_id) and _digest(expected_ack_sha256) and _digest(expected_reader_entry_sha256), "independent reader pins missing")
    cap = registration_authority
    require(isinstance(cap, LiveClearMLReadbackAuthority) and _AUTHORITIES.get(id(cap)) is cap,
            "live ClearML registration authority missing; offline/plain-JSON ACK cannot release payload")
    require(0 <= time.monotonic() - cap.issued_monotonic <= 300, "live registration proof expired")
    require((cap.reader_task_id, cap.reader_entry_sha256, cap.ack_sha256, cap.registered_evidence) ==
            (expected_reader_task_id, expected_reader_entry_sha256, expected_ack_sha256, registered_evidence), "live authority binding differs")
    plan, plan_proof = _json(plan_path)
    require(plan["schema"] == "teacher2027-lowdisk-cleanup-plan-v1", "wrong cleanup schema")
    require(cap.producer_task_id == plan["task_id"], "live authority wrong producer")
    root = _path(plan["attempt_root"])
    directory = _under(plan["sequence_dir"], root)
    require(_under(plan_path, root) == directory / "cleanup-plan.json", "cleanup plan outside its sequence")
    require([directory.stat().st_dev, directory.stat().st_ino] == plan["sequence_dir_inode"], "sequence directory replaced")
    require((root.stat().st_dev, root.stat().st_ino) == (plan["attempt_root_stat"]["dev"], plan["attempt_root_stat"]["ino"]), "attempt root replaced")
    require(expected_reader_task_id != plan["task_id"], "self-reader ACK forbidden")
    ack, ack_proof = _json(ack_path)
    require(ack_proof["sha256"] == expected_ack_sha256, "ACK registered SHA mismatch")
    require(ack["schema"] == "teacher2027-evidence-readback-ack-v1", "wrong ACK schema")
    require(ack["producer_task_id"] == plan["task_id"] and ack["sequence_id"] == plan["sequence_id"], "ACK task/sequence mismatch")
    require(ack["reader_task_id"] == expected_reader_task_id and ack["reader_entry_sha256"] == expected_reader_entry_sha256 and type(ack["reader_exit_code"]) is int and ack["reader_exit_code"] == 0, "reader identity/self-reported validation exit mismatch")
    require(ack["cleanup_plan_sha256"] == plan_proof["sha256"] and ack["evidence_manifest_sha256"] == plan["evidence_manifest_sha256"], "ACK plan/manifest join")
    require(all(ack[key] is True for key in ("complete_eof", "registered_sha256_verified", "all_members_sha256_verified", "sequence_validation_passed")), "incomplete independent readback/validation")
    require(set(registered_evidence) == {"producer_task_id", "key", "uri", "bytes", "sha256"}, "live registered artifact binding incomplete")
    require(registered_evidence["producer_task_id"] == plan["task_id"] and _integer(registered_evidence["bytes"], 1) and _digest(registered_evidence["sha256"]), "invalid artifact registration")
    require(ack["artifact"] == registered_evidence, "ACK artifact differs from current registration")
    manifest, manifest_proof = _json(plan["evidence_manifest_path"])
    require(manifest_proof["sha256"] == plan["evidence_manifest_sha256"], "evidence manifest changed")
    expected_members = list(manifest["members"]) + [
        {"path": str(Path(plan["evidence_manifest_path"]).relative_to(root)), "bytes": manifest_proof["bytes"], "sha256": manifest_proof["sha256"]},
        {"path": str(Path(plan_path).absolute().relative_to(root)), "bytes": plan_proof["bytes"], "sha256": plan_proof["sha256"]}]
    require(len(ack["members"]) == len(expected_members) and sorted(ack["members"], key=lambda r:r["path"]) == sorted(expected_members, key=lambda r:r["path"]), "ACK missing/extra/wrong retained member")
    for row in expected_members:
        path = _under(root / row["path"], root)
        proof = _file(path)
        require((proof["bytes"], proof["sha256"]) == (row["bytes"], row["sha256"]), "retained evidence changed after independent readback")
    report, _ = _json(plan["report_path"])
    collected, _ = _json(directory / "receipt.json")
    binding, _ = _json(directory / "collection-binding.json")
    _validate_report(report, collected, binding, plan["sequence_id"], plan["expected_events"], plan["expected_factors"], plan["expected_model_sha256"], plan["original_files"]["sequence-0.sqlite"]["sha256"])
    require({row["name"] for row in plan["derived"]} == set(DERIVED_TO_ORIGINAL) and len(plan["derived"]) == 3, "exact three cleanup targets required")
    payloads = []
    for row in plan["derived"]:
        path = _under(root / row["relative_path"], root)
        require(path == directory / row["name"], "cleanup target outside exact sequence")
        original = _path(row["original_path"])
        require(original == _path(plan["native_dir"]) / DERIVED_TO_ORIGINAL[row["name"]], "original mapping changed")
        require(not original.is_relative_to(root), "original inside cleanup tree")
        require(_stat(path.lstat()) == row["stat"] and _stat(original.lstat()) == row["original_stat"], "payload/original changed since full SHA proof")
        require(row["stat"]["nlink"] == 1 and (row["stat"]["dev"],row["stat"]["ino"]) != (row["original_stat"]["dev"],row["original_stat"]["ino"]), "original hardlink forbidden")
        payloads.append(path)
    exit_proof = _quiescent(process, plan["task_id"], plan["sequence_id"], payloads)
    require(exit_proof["pid"] == plan["child"]["pid"], "different child at cleanup")
    before = shutil.disk_usage(directory).free
    ledger_path = directory / "cleanup-ledger.jsonl"
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    removed = []
    with ledger_path.open("xb") as ledger:
        def emit(value):
            ledger.write(canonical(value) + b"\n")
            ledger.flush()
            os.fsync(ledger.fileno())
        emit({"event": "begin", "task_id": plan["task_id"], "sequence_id": plan["sequence_id"],
              "plan_sha256": plan_proof["sha256"], "ACK_sha256": ack_proof["sha256"], "reader_task_id": expected_reader_task_id,
              "before_free_bytes": before, "actual_child_exit": exit_proof})
        try:
            for row in plan["derived"]:
                require([os.fstat(fd).st_dev, os.fstat(fd).st_ino] == plan["sequence_dir_inode"], "directory handle changed")
                require(_stat(os.stat(row["name"], dir_fd=fd, follow_symlinks=False)) == row["stat"], "target changed before unlink")
                os.unlink(row["name"], dir_fd=fd)
                os.fsync(fd)
                removed.append(row["name"])
                emit({"event": "unlinked", "name": row["name"], "bytes": row["bytes"], "sha256": row["sha256"], "original_retained": row["original_path"]})
        except BaseException as exc:
            emit({"event": "interrupted", "removed": removed, "error_type": type(exc).__name__, "automatic_resume": False})
            raise
        finally:
            os.close(fd)
        after = shutil.disk_usage(directory).free
        result = {"event": "complete", "task_id": plan["task_id"], "sequence_id": plan["sequence_id"], "removed": removed,
                  "logical_bytes_removed": sum(row["bytes"] for row in plan["derived"]),
                  "before_free_bytes": before, "after_free_bytes": after, "observed_free_byte_change": after-before,
                  "space_delta_may_include_concurrent_activity": True, "all_originals_retained": True,
                  "small_evidence_retained": True, "ledger_path": str(ledger_path)}
        emit(result)
    return result
