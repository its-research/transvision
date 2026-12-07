"""Fault-inject sequence transport; confirm durable bytes precede local release."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import time
import types

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream)


cases = {}
for mode in ("success", "upload_failure", "remote_mismatch", "index_upload_failure",
             "source_mutation", "journal", "symlink"):
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        destination = base / "rank-0/0000"
        destination.mkdir(parents=True)
        with sqlite3.connect(destination / "state.sqlite") as db:
            db.execute("CREATE TABLE evidence(value TEXT)")
            db.execute("INSERT INTO evidence VALUES('complete')")
        (destination / "audit.json").write_text('{"complete":true}\n')
        original = {str(p.relative_to(destination)): p.read_bytes() for p in destination.iterdir()}
        outside = base / "previous-result.sqlite"
        outside.write_bytes(b"previous-result-must-survive")
        if mode == "journal":
            (destination / "state.sqlite-journal").write_bytes(b"retain-journal")
        if mode == "symlink":
            (destination / "outside").symlink_to(outside)
        remote = {}

        def upload_verified_archive(task, key, archive):
            if mode == "upload_failure":
                raise RuntimeError("upload failed")
            remote[key] = archive.read_bytes()
            if mode == "remote_mismatch":
                raise ValueError("full byte readback mismatch")
            write(archive.with_name(key + "-byte-readback.json"),
                  {"full_remote_byte_readback": True, "sha256": sha(archive),
                   "bytes": archive.stat().st_size})
            archive.unlink()
            if mode == "source_mutation":
                (destination / "unknown-new-file").write_bytes(b"concurrent change")

        def upload(key, artifact_object, wait_on_upload):
            assert wait_on_upload
            if mode == "index_upload_failure":
                raise RuntimeError("index upload failed")
            remote[key] = Path(artifact_object).read_bytes()

        task = types.SimpleNamespace(id="controlled-test-task", upload_artifact=upload)
        scope = dict(Path=Path, sha=sha, json=json, write=write, tarfile=tarfile, time=time,
                     upload_verified_archive=upload_verified_archive)
        exec(compile((ROOT / "sequence_storage.py").read_text(), "sequence_storage.py", "exec"), scope)
        failed = False
        try:
            result = scope["preserve_completed_sequence"](task, base, 0, "0000", destination)
        except (RuntimeError, AssertionError, ValueError):
            failed = True
        assert failed == (mode != "success"), mode
        assert outside.read_bytes() == b"previous-result-must-survive"
        if failed:
            for name, data in original.items():
                assert (destination / name).read_bytes() == data
        else:
            assert not destination.exists()
            import io
            with tarfile.open(fileobj=io.BytesIO(remote[result["artifact"]]), mode="r:gz") as archive:
                actual = {}
                for member in archive.getmembers():
                    if member.isfile():
                        actual[member.name.removeprefix("rank-0/0000/")] = archive.extractfile(member).read()
            assert actual == original
            assert hashlib.sha256(remote[result["artifact"]]).hexdigest() == result["archive_sha256"]
            assert json.loads(remote[result["artifact"] + "-storage"]) == result
        cases[mode] = True
report = {"cases": cases, "passed": True, "mock_transport_only": True,
          "source_sha256": sha(ROOT / "sequence_storage.py"), "scientific_acceptance": False}
(ROOT / "sequence-storage-check.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
