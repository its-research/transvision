"""Candidate full-six-check adapter. External metadata/isolation gates mandatory.

Uses the original native/compact independent reader, frozen oracle, and exact
AST-reversible trajectory adapter. This file does not dispatch or grant admission.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sqlite3
import sys
import time
from types import SimpleNamespace

DRIVER_SHA = "7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75"
TRAJECTORY_SHA = "37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9"
NUMERIC_SHA = "2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5"
PINS = {
    "ordered_teacher_candidate_pool": "31617282a9439c93d955ca36c29cebdb186b3e7c52665a97809c6a1e6ab1c867",
    "ordered_teacher_trajectory_adapter": "f749bb85bfca927f98a6d3eb21421cf02e761797f51a52c127341a6a9728cdf8",
    "compact_teacher_reader": "99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pinned(module, expected):
    path = Path(module.__file__).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)) or digest(path) != expected:
        raise ValueError("unbound source: " + str(path))


def verify_schema(database, expected_sha, sequence):
    path = Path(database)
    before = path.stat()
    if path.is_symlink() or digest(path) != expected_sha:
        raise ValueError("complete admitted database SHA required")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        columns = {row[1]: row[2] for row in db.execute("PRAGMA table_info(priority_probe_witnesses)")}
        if not {"sha", "raw_bytes", "payload"} <= columns.keys():
            raise ValueError("unsupported frozen witness schema")
    after = path.stat()
    fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if fields(before) != fields(after):
        raise ValueError("database changed during schema/source admission")
    return dict(sequence_id=sequence, database_sha256=expected_sha, witness_columns=columns)


def oracle_context(acceptor, checkpoint, sequence, evidence, *, manifest, mode="candidate2"):
    """Supply frozen helper's existing oracle_context argument; unchanged helper.

Manifest must be SHA-bound by the outside launcher, including this module and
all recording dependencies. mode=baseline is ONLY for a separate authorized
control. No baseline arm is run implicitly before a production sequence.
"""
    if sys.platform != "linux" or not __debug__ or mode not in ("baseline", "candidate2"):
        raise ValueError("explicit Linux candidate/control required")
    if len(sequence) != 4 or not sequence.isdigit():
        raise ValueError("original sequence identity required")
    root = Path(__file__).resolve().parent
    required = {"parallel_sequence.py", "ordered_teacher_result_recording_adapters.py",
                "ordered_teacher_complete_result_stream.py", *(k + ".py" for k in PINS)}
    if not required <= manifest.keys():
        raise ValueError("incomplete external source manifest")
    for name in required:
        if Path(name).name != name or digest(root / name) != manifest[name]:
            raise ValueError("source manifest differs: " + name)
    loaded = {}
    for name, expected in PINS.items():
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != root / (name + ".py"):
            raise ValueError("ambient module import")
        pinned(module, expected)
        loaded[name] = module
    recording = importlib.import_module("ordered_teacher_result_recording_adapters")
    streams = importlib.import_module("ordered_teacher_complete_result_stream")
    for module in (recording, streams):
        if Path(module.__file__).resolve() != root / (module.__name__ + ".py"):
            raise ValueError("ambient recording module")
    driver, refs = acceptor.modules()
    pinned(driver, DRIVER_SHA)
    parent = refs["trajectory"]
    pinned(parent, TRAJECTORY_SHA)
    pinned(parent.numeric, NUMERIC_SHA)
    admission = refs["cache203"].CacheAdmission(2027, checkpoint)
    if refs["fresh"].ATOL != 1e-8 or refs["fresh"].RTOL != 1e-8:
        raise ValueError("original tolerance changed")
    evidence = Path(evidence)
    evidence.mkdir(mode=0o700)
    used = False

    def verify(database, expected_sha, original_refs, bound_admission, progress):
        nonlocal used
        if used or original_refs is not refs or bound_admission is not admission:
            raise ValueError("one full sequence per isolated numerical process")
        used = True
        schema = verify_schema(database, expected_sha, sequence)
        stream = streams.CompleteResultStream(evidence / "candidate-results.jsonl")
        pool_module = loaded["ordered_teacher_candidate_pool"]
        adapter = loaded["ordered_teacher_trajectory_adapter"]
        reader_path = root / "compact_teacher_reader.py"
        target_called = False
        start = time.monotonic()

        class ObservedStream:
            def append(self, *args):
                stream.append(*args)
                if stream.count % 100 == 0:
                    progress(dict(stage="independent_candidate_results", sequence_id=sequence,
                                  completed_candidates=stream.count,
                                  elapsed_seconds=time.monotonic() - start))

        def trajectory(db, sha, callback):
            nonlocal target_called
            if target_called or str(db) != str(database) or sha != expected_sha:
                raise ValueError("wrong trajectory database or duplicate call")
            target_called = True
            if mode == "baseline":
                with recording.record_original_numeric_calls(parent.numeric, stream):
                    return parent.verify_database(db, sha, callback)
            # Pool is created only when trajectory begins and always joins before
            # return; the other five checks execute their original code paths.
            with pool_module.CandidateVerifierPool(parent.numeric.__file__, reader_path,
                    PINS["compact_teacher_reader"], db, sha, sequence, 2) as pool:
                observed = recording.RecordingPool(pool, ObservedStream())
                adapted = adapter.bind_original(parent, parent.__file__, observed)
                progress(dict(stage="candidate_pool_started", candidate_workers=2,
                              submission_window=4, sequence_id=sequence))
                result = adapted(db, sha, callback)
                progress(dict(stage="candidate_pool_results_complete", sequence_id=sequence,
                              completed_candidates=stream.count))
                return result

        local_refs = dict(refs, trajectory=SimpleNamespace(verify_database=trajectory))
        passed = False
        try:
            result = driver.verify_sequence(database, expected_sha, local_refs, admission, progress)
            if not target_called or result["targets"]["labels"] != stream.count:
                raise ValueError("complete candidate result coverage differs")
            if digest(database) != expected_sha:
                raise ValueError("final full database SHA differs")
            passed = True
            return result
        finally:
            sealed = stream.close()
            report = dict(sequence_id=sequence, mode=mode, schema=schema, result_stream=sealed,
                          numerical_checks_returned=passed, wall_seconds=time.monotonic() - start,
                          external_source_join_pending=True, automatic_retry=False)
            with (evidence / "adapter-terminal.json").open("x") as target:
                json.dump(report, target, indent=2, allow_nan=False)

    return SimpleNamespace(verify_sequence=verify), refs, admission
