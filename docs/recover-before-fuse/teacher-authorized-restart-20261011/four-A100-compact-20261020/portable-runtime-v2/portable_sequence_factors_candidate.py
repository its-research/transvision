"""Read final-model reference provenance and check one teacher's stored factors.

No training or replay is performed. Existing accepted model references are
reused; each new teacher database must independently pass the frozen arithmetic.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parent
FACTOR_SHA = "e80e39200dc67dbb836cd0ac78a4dfd580b1cea7ded514889f9397a2f465e9cc"
EVIDENCE_ROOT = Path("/Volumes/Data/test/recover-before-fuse")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024**2), b""):
            h.update(data)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load_references(plan, *, relocation):
    files = {}
    def read(path, digest):
        path = Path(path).absolute()
        local = relocation.resolve(path, digest)
        files[str(path)] = digest
        return json.loads(local.read_bytes())
    index = read(EVIDENCE_ROOT / "receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json",
                 plan["numeric_reference_admission_sha256"])
    entries = [r for r in index["seeds"] if r["seed"] == plan["seed"]]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["training_task_id"] == plan["checkpoint"]["task"]
    assert entry["numeric_failures"] == 0
    assert entry["prediction_byte_proof_sha256"] == plan["forward_full_byte_and_coverage_admission_sha256"]
    assert entry["numeric_completion_sha256"] == plan["final_refit_NN_numeric_completion_sha256"]
    assert entry["training_byte_proof_sha256"] == plan["final_refit_training_byte_admission_sha256"]
    checkpoint = read(next(path for path, row in relocation.mapping.items() if row["role"] == "checkpoint"), plan["checkpoint"]["sha256"])
    assert checkpoint["seed"] == plan["seed"] == 3407
    assert checkpoint["model_sha256"] == plan["final_refit_model_sha256"]
    read(entry["training_byte_proof"], entry["training_byte_proof_sha256"])
    proof_path = Path(entry["prediction_byte_proof"])
    proof = read(proof_path, entry["prediction_byte_proof_sha256"])
    numeric = read(entry["numeric_completion"], entry["numeric_completion_sha256"])
    assert proof["seed"] == numeric["seed"] == 3407
    assert proof["all_registered_output_bytes_verified"] is proof["all_46_train_sequences_row_coverage_verified"] is True
    assert numeric["full_independent_numeric_pass"] is True
    assert numeric["atol"] == numeric["rtol"] == 1e-4
    assert numeric["weights_sha256"] == proof["weights_sha256"] == checkpoint["weights"]["sha256"]
    assert numeric["prediction_proof_sha256"] == entry["prediction_byte_proof_sha256"]
    expected = {}
    for spec in plan["forward_outputs"]:
        assert spec == proof["artifacts"][spec["key"]]
        assert spec["task"] == proof["task_id"] == entry["forward_task_id"]
        path = proof_path.parent / (spec["key"] + ".jsonl")
        local = relocation.resolve(path, spec["sha256"])
        assert local.stat().st_size == spec["bytes"]
        files[str(path)] = spec["sha256"]
        with local.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                rows = expected.setdefault(row["sequence_id"], [])
                assert type(row["row"]) is int and row["row"] == len(rows)
                assert row["logits"] and all(math.isfinite(v) for v in row["logits"])
                assert row["context_indices"][-1] == row["row"]
                assert len(row["context_indices"]) == len(row["logits"])
                rows.append(row)
    event_path = EVIDENCE_ROOT / "artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed3407/events.json"
    envelope = read(event_path, plan["events"]["sha256"])
    assert relocation.resolve(event_path, plan["events"]["sha256"]).stat().st_size == plan["events"]["bytes"]
    assert envelope["cache_manifest_sha256"] == plan["cache_manifest"]["sha256"]
    assert set(expected) == set(envelope["origin_us_by_sequence"]) and len(expected) == 46
    assert {sid:len(rows) for sid, rows in expected.items()} == proof["sequence_counts"]
    assert sum(map(len, expected.values())) == entry["rows"] == proof["rows"] == numeric["rows"]
    assert len(numeric["sequences"]) == 46
    assert {r["sequence_id"]:r["rows"] for r in numeric["sequences"]} == proof["sequence_counts"]
    assert all(r["failures"] == 0 for r in numeric["sequences"])
    assert all(sha(relocation.resolve(path, digest)) == digest for path, digest in files.items())
    binding = dict(seed=3407, checkpoint_sha256=plan["checkpoint"]["sha256"],
                   final_model_sha256=plan["final_refit_model_sha256"],
                   numeric_reference_admission_sha256=plan["numeric_reference_admission_sha256"],
                   submitted_plan_sha256=hashlib.sha256(canonical(plan)).hexdigest(),
                   per_sequence_rows={s:len(v) for s,v in expected.items()}, reference_rows=entry["rows"],
                   reference_files=files, new_teacher_factor_reports=0, scientific_acceptance=False)
    return dict(binding=binding, expected=expected, origins=envelope["origin_us_by_sequence"])


def verify_sequence(database, row, *, sequence, references):
    path = Path(database).absolute()
    assert not any(p.is_symlink() for p in (path, *path.parents))
    assert not any(Path(str(path) + suffix).exists() for suffix in ("-journal", "-wal", "-shm"))
    assert sha(path) == row["sha256"] and path.stat().st_size == row["bytes"]
    source = ROOT / "independent-storage-v2/factors.py"
    assert sha(source) == FACTOR_SHA
    spec = importlib.util.spec_from_file_location("_compact_teacher_original_factors", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.verify_factors(path, references["expected"][sequence], references["origins"][sequence])
    assert result["rows"] == references["binding"]["per_sequence_rows"][sequence]
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        assert db.execute("SELECT count(*) FROM potentials p LEFT JOIN observations o ON p.i=o.i WHERE o.i IS NULL").fetchone() == (0,)
    assert sha(source) == FACTOR_SHA and sha(path) == row["sha256"]
    return dict(result, sequence_id=sequence, database_sha256=row["sha256"],
                reference_binding=references["binding"], factor_oracle_sha256=FACTOR_SHA,
                scientific_acceptance=False)


def verify_reference_files(references, plan, *, relocation):
    binding = references["binding"]
    assert binding["checkpoint_sha256"] == plan["checkpoint"]["sha256"]
    assert binding["final_model_sha256"] == plan["final_refit_model_sha256"]
    assert binding["numeric_reference_admission_sha256"] == plan["numeric_reference_admission_sha256"]
    assert binding["submitted_plan_sha256"] == hashlib.sha256(canonical(plan)).hexdigest()
    assert set(references["expected"]) == set(references["origins"]) == set(binding["per_sequence_rows"])
    assert len(references["expected"]) == 46
    assert {s:len(v) for s,v in references["expected"].items()} == binding["per_sequence_rows"]
    assert sum(binding["per_sequence_rows"].values()) == binding["reference_rows"]
    assert binding["reference_files"]
    assert all(sha(relocation.resolve(path, digest)) == digest for path, digest in binding["reference_files"].items())
