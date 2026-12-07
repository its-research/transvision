"""Real >256 MiB storage roundtrip; no teacher/GPU work or workload truncation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


codec_path = REPO / "transvision/models/event_track_v2x/compact_witness_storage.py"
reader_path = REPO / "tools/event_track_v2x/compact_teacher_live_reader.py"
codec = module(codec_path, "large_witness_codec")
reader = module(reader_path, "large_witness_reader")
started = time.monotonic()
db = sqlite3.connect(":memory:")
codec.create_tables(db)
value = {"large_list": ["x" * (256 * 1024**2 + 1)], "kind": "storage_qualification_only"}
expected = hashlib.sha256(codec.canonical(value)).hexdigest()
key = codec.store(db, value)
del value
assert key == expected
raw_bytes = db.execute("SELECT raw_bytes FROM priority_probe_witnesses WHERE sha=?", (key,)).fetchone()[0]
assert raw_bytes > 256 * 1024**2
for decode in (codec.read, reader.decode):
    raw = decode(db, key)
    assert len(raw) == raw_bytes and hashlib.sha256(raw).hexdigest() == expected
    del raw
report = {
    "actual_raw_bytes": raw_bytes, "sha256": expected,
    "writer_and_independent_reader_exact": True, "elapsed_seconds": time.monotonic() - started,
    "codec_sha256": hashlib.sha256(codec_path.read_bytes()).hexdigest(),
    "reader_sha256": hashlib.sha256(reader_path.read_bytes()).hexdigest(),
    "scientific_acceptance": False,
    "scope": "Synthetic large record storage qualification, not real teacher targets or a memory capacity guarantee",
}
db.close()
(ROOT / "large-witness-check.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
