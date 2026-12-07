"""Independent target/trajectory entry for one collected compact sequence.

Run real cohorts only in a separately admitted CPU environment. This module
does not launch jobs, grant resource admission, qualify model factors, or assert
full scientific acceptance. Archive originals and unsuccessful work survive.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tarfile

from collect_sequences import relative_name, sha, validate_index

ROOT = Path(__file__).resolve().parent
TASK_ID = "75f081a82a3a4d4eb115437c2e27e69c"
SCHEMA = "persistent_exclusive_completion_teacher_shared_probe_witness_v2"
PINS = {
    "oracle.py": "686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78",
    "trajectory.py": "6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b",
    "compact_teacher_live_reader.py": "42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720",
    "compact_teacher_live_oracle_adapter.py": "3e847f20f3951e8ae79f7fc874157788e0909418eed530c60dffa83ab79070d8",
    "native_rows.py": "9be1b2f98ec1fe84b1ae332dfe9d7a192f259e99d868f1263a0301b3e8ddc8c3",
    "factors.py": "e80e39200dc67dbb836cd0ac78a4dfd580b1cea7ded514889f9397a2f465e9cc",
}
SOURCE_EXPECTATION_SHA = "a24c112dd1bf8b9a0b6aaf6f6126c7b3038a245bc44e7ae7bef4a87609bf3e6f"
FACTOR_ENTRY_SHA = "4d404714c00911f8c9e230562d32073d4a4b9dc9d44aec5fff2f1e6cbb3d4892"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def collection_binding(directory, sequence):
    """Recheck terminal metadata, full cohort coverage and the selected archive."""
    directory = Path(directory).absolute()
    assert not any(p.is_symlink() for p in (directory, *directory.parents))
    submission = json.loads((ROOT / "submission.json").read_text())
    assert submission["task_id"] == TASK_ID
    plan = submission["plan"]
    assert sha(ROOT / "teacher3407_combined_storage_candidate.py") == plan["bootstrap_sha256"]
    registry = json.loads((directory / "manifest.json").read_text())
    snapshots = {}

    def read(name, expected=None):
        path = directory / name
        assert path.is_file() and not path.is_symlink()
        digest = sha(path)
        if expected is not None:
            assert path.stat().st_size == expected["content_size"] and digest == expected["hash"]
        snapshots[name] = digest
        return json.loads(path.read_text())

    receipt = read("receipt", registry["receipt"])
    source = read("exclusive-source-manifest", registry["exclusive-source-manifest"])
    for key, plan_key in (
        ("bootstrap_sha256", "bootstrap_sha256"), ("patches", "exclusive_patches"),
        ("source_replacements", "source_replacements"), ("configuration", "configuration"),
        ("original_source", "source"),
    ):
        assert source[key] == plan[plan_key]
    assert sha(ROOT / 'combined_binding.py') == 'b38876d0c4d623d6f8cadfb4d4001d8d321d038bb322faaf100a80cdc602516c'
    from combined_binding import validate_combined_source
    gate = read('paired-gate-registered-readback.json')
    assert registry['replay-rank-admission']['hash'] == gate['archive_sha256']
    assert registry['replay-rank-admission']['content_size'] == gate['archive_bytes']
    validate_combined_source(source, plan, gate)
    events = read("events.json", {"hash": plan["events"]["sha256"],
                                "content_size": plan["events"]["bytes"]})
    records, readbacks = {}, {}
    for rank in receipt["ranks"]:
        for row in rank["sequences"]:
            key = f"replay-rank{rank['rank']}-sequence{row['sequence_id']}"
            relative_name(key)
            records[key] = read(key + "-storage", registry[key + "-storage"])
            readbacks[key] = read(key + "-byte-readback", registry[key + "-byte-readback"])
    indexes = validate_index(receipt, plan, TASK_ID, events, registry, records, readbacks)
    collection = read("collection.json")
    assert collection["task_id"] == TASK_ID and collection["full_transport_readback"] is True
    assert len(collection["sequences"]) == 46
    collected = {r["artifact"]: r for r in collection["sequences"]}
    assert len(collected) == 46 and set(collected) == {r["artifact"] for r in indexes}
    for record in indexes:
        row = collected[record["artifact"]]
        assert row["archive_sha256"] == record["archive_sha256"]
        assert row["all_member_bytes_verified"] is True and row["members"] == len(record["members"])
    matches = [r for r in indexes if r["sequence_id"] == sequence]
    assert len(matches) == 1
    snapshots["manifest.json"] = sha(directory / "manifest.json")
    snapshots["submission.json"] = sha(ROOT / "submission.json")
    return matches[0], plan, [e for e in events["events"] if e["sequence_id"] == sequence], snapshots


def materialize_sequence(archive_path, record, output):
    """Stream exact indexed bytes into a new directory; never extract tar paths."""
    archive_path, output = Path(archive_path), Path(output).absolute()
    assert not any(p.is_symlink() for p in (archive_path, *archive_path.parents, output, *output.parents))
    assert archive_path.stat().st_size == record["archive_bytes"]
    assert sha(archive_path) == record["archive_sha256"]
    root = str(relative_name(record["archive_member_root"]))
    expected = {root + "/" + str(relative_name(m["path"])): m for m in record["members"]}
    assert len(expected) == len(record["members"]) and not output.exists()
    assert shutil.disk_usage(output.parent).free > sum(m["bytes"] for m in expected.values())
    output.mkdir()
    seen, files = set(), set()
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            name = str(relative_name(member.name))
            assert name not in seen and (name == root or name.startswith(root + "/"))
            seen.add(name)
            assert member.isfile() or member.isdir()
            if member.isdir():
                continue
            assert name in expected and member.size == expected[name]["bytes"]
            row = expected[name]
            target = output / row["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            digest, total = hashlib.sha256(), 0
            with archive.extractfile(member) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(1024**2), b""):
                    total += len(block)
                    assert total <= row["bytes"]
                    destination.write(block)
                    digest.update(block)
            assert total == row["bytes"] and digest.hexdigest() == row["sha256"]
            files.add(name)
    assert files == set(expected)
    assert sha(archive_path) == record["archive_sha256"]
    return output


def bind_database(path, row, *, sequence, configuration, events):
    path = Path(path).absolute()
    assert path.is_file() and not any(p.is_symlink() for p in (path, *path.parents))
    assert not any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal", "-shm"))
    assert path.stat().st_size == row["bytes"] and sha(path) == row["sha256"]
    assert events and all(e["sequence_id"] == sequence for e in events)
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        metadata = {k: json.loads(v) for k, v in db.execute("SELECT k,v FROM meta")}
        assert metadata["schema"] == SCHEMA and metadata["sequence_id"] == sequence
        assert metadata["config"] == dict(configuration["limits"], state=configuration["state"])
        count = 0
        for ordinal, event_id, payload, prediction_bytes in db.execute(
                "SELECT ordinal,event_id,audit,prediction FROM events ORDER BY ordinal"):
            assert ordinal == count and count < len(events)
            event = events[count]
            assert event_id == event["event_id"]
            audit = json.loads(payload)
            assert audit["sequence_id"] == sequence and audit["event_id"] == event_id
            assert audit["kind"] == SCHEMA
            prediction = json.loads(prediction_bytes)
            assert prediction["sequence_id"] == sequence
            for field, saved in (("frame_id", "frame_id"),
                                 ("reference_us", "box_reference_timestamp_us"),
                                 ("decision_us", "decision_timestamp_us")):
                assert prediction[saved] == event[field]
            count += 1
        assert count == len(events) == metadata["state"]["events"]
    return {"database_sha256": row["sha256"], "sequence_id": sequence, "events": count}


def load_oracles():
    folder = ROOT / "independent-storage-v2"
    for name, digest in PINS.items():
        assert sha(folder / name) == digest
    # Fresh processes must not inherit a different module of the same name.
    for name in ("compact_teacher_live_reader", "compact_teacher_live_oracle_adapter"):
        if name in sys.modules:
            assert Path(sys.modules[name].__file__).resolve() == (folder / (name + ".py")).resolve()
    sys.path.insert(0, str(folder))
    from compact_teacher_live_oracle_adapter import bind_compact_sqlite
    spec = importlib.util.spec_from_file_location("_compact_sequence_trajectory", folder / "trajectory.py")
    trajectory = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trajectory)
    return trajectory, bind_compact_sqlite


def verify_targets(database, row, *, sequence, configuration, events, progress=print):
    identity = bind_database(database, row, sequence=sequence, configuration=configuration, events=events)
    trajectory, bind = load_oracles()
    scope_path = ROOT / "teacher_jumps_scope.py"
    assert sha(scope_path) == "8d60af6f26d864777f7c7b0841200f249ec3e05ace7f3afbc4b7438c4ad731c3"
    assert sha(ROOT / "jumps_once.py") == "ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956"
    scope_spec = importlib.util.spec_from_file_location("_teacher_structural_jumps_scope", scope_path)
    scope_module = importlib.util.module_from_spec(scope_spec)
    scope_spec.loader.exec_module(scope_module)
    with scope_module.installed(trajectory.numeric, progress) as structural:
        with bind(database, row["sha256"], [
            (trajectory, PINS["trajectory.py"]), (trajectory.numeric, PINS["oracle.py"]),
        ]) as adapter:
            structural["current_phase"] = "numeric"
            numeric = trajectory.numeric.verify_database(database, row["sha256"], progress=progress)
            structural["current_phase"] = "trajectory"
            trace = trajectory.verify_database(database, row["sha256"], progress=progress)
            assert adapter.open_count == 2
        structural["current_phase"] = "completed"
    for result in (numeric, trace):
        assert result["atol"] == result["rtol"] == 1e-8
        assert result["events"] == len(events) and result["database_sha256"] == row["sha256"]
        assert result["all_18_features_and_signed_targets_independently_recomputed"] is True
    assert numeric["labels"] == trace["labels"]
    assert bind_database(database, row, sequence=sequence, configuration=configuration, events=events) == identity
    assert sha(database) == row["sha256"]
    for name, digest in PINS.items():
        assert sha(ROOT / "independent-storage-v2" / name) == digest
    return dict(identity, numeric=numeric, trajectory=trace, oracle_sources=PINS,
                structural_optimization=structural,
                scientific_acceptance=False,
                remaining_gates=["qualified model/cache and independent factor parity",
                                 "complete causal dataset/source admission and all 46 sequence join"])


def verify_collected_sequence(collection, sequence, output, *, reference_bundle, progress=print):
    collection, output = Path(collection), Path(output)
    record, plan, events, snapshot = collection_binding(collection, sequence)
    assert plan["seed"] == 3407 and plan["world_size"] == 4
    factor_path = ROOT / "portable_sequence_factors_candidate.py"
    assert sha(factor_path) == FACTOR_ENTRY_SHA
    factor_spec = importlib.util.spec_from_file_location("_teacher_sequence_factor_entry", factor_path)
    factors = importlib.util.module_from_spec(factor_spec)
    factor_spec.loader.exec_module(factors)
    assert sha(ROOT / 'relocated_references.py') == 'be782da4da0f1325f612a0f4056e0c6ae038324dcc4478e72333e92e01b3a038'
    assert sha(ROOT / 'prepare_target_reference_bundle.py') == 'b0798ae667bd72ae6e2bd9c1fcae1aa4f3036285d3e09dea00bc4f93bb8b6fd7'
    assert sha(ROOT / 'target-reference-transport-inventory-20261021.json') == '7a5b46c1e5acca6596423d8b9a7dab376dd86fb05f64e7c8eca7ad8bcde8b688'
    from relocated_references import RelocatedReferences
    relocation = RelocatedReferences(reference_bundle, ROOT / "target-reference-transport-inventory-20261021.json", '7a5b46c1e5acca6596423d8b9a7dab376dd86fb05f64e7c8eca7ad8bcde8b688')
    references = factors.load_references(plan, relocation=relocation)
    factors.verify_reference_files(references, plan, relocation=relocation)
    materialize_sequence(collection / record["artifact"], record, output)
    rows = [r for r in record["members"] if r["path"].endswith(".sqlite")]
    assert len(rows) == 1
    row = rows[0]
    native = verify_native_sequence(output, record, plan, events)
    result = verify_targets(output / row["path"], row, sequence=sequence,
                            configuration=plan["configuration"], events=events, progress=progress)
    result["original_factors"] = factors.verify_sequence(output / row["path"], row,
                                                        sequence=sequence, references=references)
    factors.verify_reference_files(references, plan, relocation=relocation)
    assert sha(factor_path) == FACTOR_ENTRY_SHA
    result["factor_entry_sha256"] = FACTOR_ENTRY_SHA
    assert native["labels"] == result["numeric"]["labels"]
    result["native_streams"] = native
    result["remaining_gates"] = ["Qualified dataset/cache/model and full causal trajectory admission",
                                 "Complete 46-sequence joined target and factor reports"]
    assert collection_binding(collection, sequence) == (record, plan, events, snapshot)
    result.update(task_id=TASK_ID, rank=record["rank"], archive_sha256=record["archive_sha256"],
                  collection_snapshot=snapshot, driver_sha256=sha(Path(__file__)),
                  submitted_plan_sha256=hashlib.sha256(canonical(plan)).hexdigest())
    # Preserve staged evidence even after success; any release is a separate action.
    with (output / "independent-targets.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def verify_native_sequence(directory, record, submitted_plan, events):
    """Bind the original sequence streams, runtime sources, model and chain."""
    directory = Path(directory).absolute()
    assert not any(p.is_symlink() for p in (directory, *directory.parents))
    members = {m["path"]: m for m in record["members"]}
    assert len(members) == len(record["members"])
    for name, member in members.items():
        relative_name(name)
        path = directory / name
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == member["bytes"] and sha(path) == member["sha256"]
    plan = json.loads((directory / "plan.json").read_text())
    receipt = json.loads((directory / "receipt.json").read_text())
    assert plan["fixture"] is receipt["fixture"] is False
    assert receipt["status"] == "software_replay_completed"
    assert plan["configuration"] == submitted_plan["configuration"]
    assert plan["configuration"]["allocation"] == "teacher"
    assert plan["protocol"]["dataset"] == plan["model_binding"]["dataset"] == "spd"
    assert plan["protocol"]["split"] == plan["model_binding"]["fit_split"] == "train"
    model = plan["model_binding"]
    assert model["seed"] == submitted_plan["seed"] == 3407
    assert model["model_sha256"] == submitted_plan["final_refit_model_sha256"]
    assert model["checkpoint_sha256"] == submitted_plan["checkpoint"]["sha256"]
    assert model["candidate_protocol"] == "rbf-all-class-top64-v1"
    assert plan["cache_sha256"] == submitted_plan["cache_manifest"]["sha256"]
    source_path = ROOT / "runtime-source-expectation.json"
    assert sha(source_path) == SOURCE_EXPECTATION_SHA
    source = json.loads(source_path.read_text())
    for a, b in (("original_source", "source"), ("source_replacements", "source_replacements"),
                 ("patches", "exclusive_patches")):
        assert source[a] == submitted_plan[b]
    assert plan["source_sha256"] == source["expected_runtime_sources"]
    for name, digest in receipt["files"].items():
        assert name in members and members[name]["sha256"] == digest
    databases = [name for name in members if name.endswith(".sqlite")]
    assert len(databases) == 1
    database = directory / databases[0]
    sid = record["sequence_id"]
    assert set(receipt["databases"]) == {sid}
    assert receipt["databases"][sid] == {"path": databases[0], "sha256": members[databases[0]]["sha256"]}
    native_path = ROOT / "independent-storage-v2/native_rows.py"
    assert sha(native_path) == PINS["native_rows.py"]
    spec = importlib.util.spec_from_file_location("_compact_native_sequence_rows", native_path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        result = native.verify_native_rows(db, plan, receipt, events,
                                          lambda name: (directory / name).open("rb"))
    assert sha(database) == members[databases[0]]["sha256"]
    assert sha(native_path) == PINS["native_rows.py"] and sha(source_path) == SOURCE_EXPECTATION_SHA
    return dict(result, database_sha256=members[databases[0]]["sha256"],
                native_plan_sha256=members["plan.json"]["sha256"],
                native_receipt_sha256=members["receipt.json"]["sha256"],
                runtime_source_expectation_sha256=SOURCE_EXPECTATION_SHA)
