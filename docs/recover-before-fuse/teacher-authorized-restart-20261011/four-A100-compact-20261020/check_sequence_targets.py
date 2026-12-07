"""Actual embedded-writer integration and rejection controls; no real acceptance."""
import ast
import base64
import copy
import hashlib
import importlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
import tempfile
import types
import zlib

from verify_sequence_targets import (bind_database, materialize_sequence, verify_targets,
                                    verify_native_sequence, canonical, sha)

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO))
# Raw-factor controls exercise the real NumPy solver, not tensor forwards.
# Satisfy import-only type declarations; fail on any tensor/model execution.
for name in ("torch", "torch.nn", "torch.nn.functional"):
    sentinel = types.ModuleType(name)
    def unavailable(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        raise RuntimeError("tensor execution outside raw-factor control: " + attr)
    sentinel.__getattr__ = unavailable
    sys.modules[name] = sentinel
sys.modules["torch"].nn = sys.modules["torch.nn"]
sys.modules["torch.nn"].functional = sys.modules["torch.nn.functional"]
class UnavailableTensorModule:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("tensor model outside raw-factor control")
sys.modules["torch.nn"].Module = UnavailableTensorModule
source = ROOT / "teacher3407-four-A100-compact-candidate.py"
tree = ast.parse(source.read_text())
patches = ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == "PATCHES" for t in n.targets)))
package = importlib.import_module("transvision.models.event_track_v2x")
for leaf in ("residual_frontier", "exclusive_completion_tracking",
             "exclusive_teacher_probe_witness", "compact_witness_storage", "compact_teacher_probe_witness"):
    name = package.__name__ + "." + leaf
    spec = patches["transvision/models/event_track_v2x/" + leaf + ".py"]
    raw = zlib.decompress(base64.b64decode(spec["data"]))
    assert hashlib.sha256(raw).hexdigest() == spec["sha256"]
    module = types.ModuleType(name)
    module.__package__ = package.__name__
    module.__file__ = str(REPO / "transvision/models/event_track_v2x" / (leaf + ".py"))
    sys.modules[name] = module
    setattr(package, leaf, module)
    exec(compile(raw, module.__file__, "exec"), module.__dict__)

from transvision.models.event_track_v2x.compact_teacher_probe_witness import CompactWitnessTeacher
from transvision.models.event_track_v2x.exclusive_completion_tracking import PersistentExclusiveCompletionConfig
from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection, PaperForestTrackingConfig
from transvision.models.event_track_v2x.identity_forest import IdentityNode

matrix_path = Path("/Volumes/Data/test/recover-before-fuse/artifacts/"
                   "rbf-exclusive-frontier-CPU-interface-v1-20261002/interface-matrix.json")
assert sha(matrix_path) == "0662e77b541fcfd88fefa9d7df3266d69f555468e1c824251505dbdff5f1484a"
base = next(c for c in json.loads(matrix_path.read_bytes())["cases"]
            if c["variant"] == "bound" and c["seed"] == 1337
            and c["regime"] == "late" and c["width"] == 1 and c["budget"] == 4)
cfg = copy.deepcopy(base["configuration"])
state = cfg.pop("state")
configuration = {"state": state, "limits": cfg}
config = PersistentExclusiveCompletionConfig(state=PaperForestTrackingConfig(**state), **cfg)
detections = tuple(RawIdentityDetection(**dict(v, node=IdentityNode(**v["node"]))) for v in base["raw"])
rows = tuple(tuple((p, float(w)) for p, w in r) for r in base["rows"])
checks = {}


def rejected(label, operation):
    try:
        operation()
    except (AssertionError, sqlite3.Error, ValueError):
        checks[label] = True
    else:
        raise AssertionError("accepted " + label)


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    database = root / "state.sqlite"
    writer = CompactWitnessTeacher(database, sequence_id="fixture", config=config)
    events = []
    predictions, audits = [], []
    submitted = json.loads((ROOT / "submission.json").read_text())["plan"]
    try:
        for ordinal, (lo, hi, clock) in enumerate(
                ((0, 2, 1100000), (2, 4, 1300000), (4, 5, 1500000), (5, 5, 1700000))):
            deliveries = [dict(sequence_id="fixture", side="vehicle-side" if r.node.source_id == 0
                               else "infrastructure-side", frame_id=r.node.frame_id,
                               arrival_us=r.node.arrival_us, frame_sha256=r.source_cache_sha256)
                          for r in detections[lo:hi]]
            event = dict(sequence_id="fixture", event_id=str(ordinal), frame_id=str(ordinal),
                         reference_us=clock, decision_us=clock, deliveries=deliveries)
            ingestion = dict(kind="persistent_cache_ingestion_v1", configuration_sha256="b" * 64,
                             cache_manifest_sha256=submitted["cache_manifest"]["sha256"],
                             request_sha256=hashlib.sha256(canonical([
                                 str(ordinal), clock, clock, deliveries])).hexdigest(),
                             new_deliveries=sorted(deliveries, key=lambda d:(d["arrival_us"],d["side"],d["frame_id"])),
                             duplicate_deliveries=[], gt_model_inputs=False,
                             candidate_protocol="rbf-all-class-top64-v1")
            commit = writer.step(detections[lo:hi], rows[lo:hi], frame_id=str(ordinal),
                                 event_id=str(ordinal), reference_us=clock, decision_us=clock,
                                 cache_ingestion=ingestion)
            predictions.append(commit.prediction_json + b"\n")
            audits.append(commit.audit_json + b"\n")
            events.append(event)
    finally:
        writer.close()
    row = dict(path=database.name, bytes=database.stat().st_size, sha256=sha(database))
    result = verify_targets(database, row, sequence="fixture", configuration=configuration,
                            events=events, progress=lambda v: None)
    assert result["events"] == 4 and result["numeric"]["labels"] > 0
    assert result["scientific_acceptance"] is False
    checks["embedded_writer_through_pinned_numeric_and_trajectory"] = True
    # Explicitly synthetic provenance envelope to exercise native stream checks.
    # No actual cache/model admission is asserted by this finite fixture.
    synthetic_plan = dict(submitted, configuration=configuration)
    native_plan = dict(configuration=configuration, fixture=False,
        expected_sequences=["fixture"], expected_events=len(events),
        events_sha256=hashlib.sha256(canonical(events)).hexdigest(),
        cache_sha256=submitted["cache_manifest"]["sha256"], protocol={"dataset":"spd","split":"train"},
        model_binding=dict(dataset="spd",fit_split="train",seed=3407,
                           model_sha256=submitted["final_refit_model_sha256"],
                           checkpoint_sha256=submitted["checkpoint"]["sha256"],
                           candidate_protocol="rbf-all-class-top64-v1"),
        source_sha256=json.loads((ROOT / "runtime-source-expectation.json").read_text())["expected_runtime_sources"])
    native_plan["configuration"] = dict(configuration, allocation="teacher")
    synthetic_plan["configuration"] = native_plan["configuration"]
    for name, payload in {"plan.json":canonical(native_plan), "predictions.jsonl":b"".join(predictions),
                          "audit.jsonl":b"".join(audits), "timings.json":canonical([
                              {"event":i,"seconds":0.0} for i in range(len(events))]),
                          "resources.json":b"{}"}.items():
        (root / name).write_bytes(payload)
    receipt = dict(fixture=False, status="software_replay_completed", completed_sequences=["fixture"],
                   completed_events=len(events), databases={"fixture":{"path":database.name,"sha256":sha(database)}},
                   files={n:sha(root/n) for n in ("plan.json","predictions.jsonl","audit.jsonl","timings.json","resources.json")})
    (root / "receipt.json").write_bytes(canonical(receipt))
    native_record = dict(sequence_id="fixture", members=[dict(path=n,bytes=(root/n).stat().st_size,
        sha256=sha(root/n)) for n in ("state.sqlite","plan.json","predictions.jsonl","audit.jsonl",
                                    "timings.json","resources.json","receipt.json")])
    native_result = verify_native_sequence(root, native_record, synthetic_plan, events)
    assert native_result["all_original_streams_and_commit_chains_verified"] is True
    assert native_result["labels"] == result["numeric"]["labels"]
    checks["actual_writer_streams_and_causal_delivery_commit_chains"] = True
    bad_plan = copy.deepcopy(synthetic_plan)
    bad_plan["checkpoint"]["sha256"] = "0" * 64
    rejected("native_wrong_model", lambda: verify_native_sequence(root, native_record, bad_plan, events))
    saved = {m["path"]:(root/m["path"]).read_bytes() for m in native_record["members"]}
    def rebound_record():
        current_receipt = json.loads((root/"receipt.json").read_text())
        current_receipt["files"] = {n:sha(root/n) for n in current_receipt["files"]}
        (root/"receipt.json").write_bytes(canonical(current_receipt))
        return dict(native_record, members=[dict(path=n,bytes=(root/n).stat().st_size,
                    sha256=sha(root/n)) for n in saved])
    # Update the outer member and receipt hashes as well, so native rejection
    # cannot pass merely because transport checks detect the altered file.
    for label, name, payload in (
        ("native_jsonl_sqlite_disagreement", "predictions.jsonl", b" " + saved["predictions.jsonl"]),
        ("native_runtime_source_mismatch", "plan.json", canonical(dict(native_plan,source_sha256={}))),
        ("native_wrong_time_schedule", "timings.json", canonical([{"event":5,"seconds":0.0}]*4)),
    ):
        (root/name).write_bytes(payload)
        changed_record = rebound_record()
        rejected(label, lambda: verify_native_sequence(root, changed_record, synthetic_plan, events))
        for restored, payload in saved.items():
            (root/restored).write_bytes(payload)
    for field, value in (("sequence_id", "other"), ("event_id", "other"), ("frame_id", "other"),
                         ("reference_us", 42), ("decision_us", 42)):
        changed = copy.deepcopy(events)
        changed[0][field] = value
        rejected(field, lambda: bind_database(database, row, sequence="fixture",
                                              configuration=configuration, events=changed))
    changed_cfg = copy.deepcopy(configuration)
    changed_cfg["state"]["active_limit"] += 1
    rejected("different_budget", lambda: bind_database(database, row, sequence="fixture",
                                                      configuration=changed_cfg, events=events))
    rejected("partial_events", lambda: bind_database(database, row, sequence="fixture",
                                                     configuration=configuration, events=events[:-1]))
    journal = Path(str(database) + "-journal")
    journal.write_bytes(b"preserve")
    rejected("open_journal", lambda: bind_database(database, row, sequence="fixture",
                                                   configuration=configuration, events=events))
    journal.unlink()
    archive_path = root / "sequence.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(database, arcname="rank-0/0000/state.sqlite")
    record = dict(archive_bytes=archive_path.stat().st_size, archive_sha256=sha(archive_path),
                  archive_member_root="rank-0/0000", members=[row])
    staged = materialize_sequence(archive_path, record, root / "staged")
    assert sha(staged / "state.sqlite") == row["sha256"] and sha(database) == row["sha256"]
    verify_targets(staged / "state.sqlite", row, sequence="fixture",
                   configuration=configuration, events=events, progress=lambda v: None)
    checks["streamed_archive_into_full_target_entry"] = True
    rejected("existing_output", lambda: materialize_sequence(archive_path, record, staged))
    for label, members in (
        ("traversal", [("../outside", b"x", False)]),
        ("symlink", [("state.sqlite", b"", True)]),
        ("duplicate_member", [("state.sqlite", database.read_bytes(), False)] * 2),
        ("wrong_member_bytes", [("state.sqlite", b"!" + database.read_bytes()[1:], False)]),
    ):
        altered = root / (label + ".tar.gz")
        with tarfile.open(altered, "w:gz") as archive:
            for name, data, symlink in members:
                info = tarfile.TarInfo("rank-0/0000/" + name)
                if symlink:
                    info.type, info.linkname = tarfile.SYMTYPE, "/tmp/outside"
                else:
                    info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        changed = dict(record, archive_bytes=altered.stat().st_size, archive_sha256=sha(altered))
        rejected(label, lambda: materialize_sequence(altered, changed, root / label))
        assert sha(database) == row["sha256"] and altered.exists()
    # A new outer digest cannot conceal wrong schema or corrupt compact chunks.
    for label, statement in (
        ("wrong_schema", "UPDATE meta SET v='\"legacy\"' WHERE k='schema'"),
        ("corrupt_compact_payload", "UPDATE priority_witness_chunks SET payload=x'00'"),
    ):
        altered = root / (label + ".sqlite")
        altered.write_bytes(database.read_bytes())
        with sqlite3.connect(altered) as db:
            db.execute(statement)
        changed = dict(row, bytes=altered.stat().st_size, sha256=sha(altered))
        rejected(label, lambda: verify_targets(altered, changed, sequence="fixture",
                                               configuration=configuration, events=events, progress=lambda v: None))

report = dict(passed=True, checks=checks, producer_sha256=sha(source),
              entry_sha256=sha(ROOT / "verify_sequence_targets.py"),
              scope="Finite embedded-writer integration and negative controls only",
              torch_import_only_sentinels=True, tensor_execution=False,
              real_sequences_verified=0, scientific_acceptance=False)
(ROOT / "sequence-target-entry-check.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
