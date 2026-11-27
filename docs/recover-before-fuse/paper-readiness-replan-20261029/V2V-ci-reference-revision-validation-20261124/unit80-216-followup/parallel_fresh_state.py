"""Parallel execution of the unchanged, SHA-pinned fresh-state oracle.

Only the two top-level row streams are partitioned. Every history query sees
the complete read-only database. Shard results are internal evidence, never
whole-unit acceptance receipts. No production modules are imported.
"""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from hashlib import sha256
from pathlib import Path
from queue import Empty
import importlib.util
import importlib
import json
import math
import multiprocessing
import os
import re
import sqlite3
import sys
import time
from urllib.parse import parse_qs, urlsplit


FROZEN_ORACLE_SHA256 = "bf98a907bb6ce95a705da3a29ac996dd46ccea99428e5ca667e8d6abb249f51a"
STATE_QUERY = re.compile(r"SELECT h,payload FROM ((?:pc[0-9]+_)?states) ORDER BY h")
EVENT_QUERY = "SELECT prediction,audit FROM events ORDER BY ordinal"
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
RESULT_FIELDS = {
    "sequence", "database_sha256", "states", "events", "predictions", "max_abs_error",
    "atol", "rtol", "stored_states_and_chosen_outputs_checked",
    "identity_search_and_partition_bound_acceptance", "paper_performance_complete",
}
_PROGRESS_QUEUE = None


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def partition_query(sql, parameters, rank, workers):
    """Return a partition only for the exact two frozen top-level queries."""
    if type(rank) is not int or type(workers) is not int or not 0 <= rank < workers:
        raise ValueError("Invalid shard rank or worker count")
    if workers == 1:
        return sql, parameters
    match = STATE_QUERY.fullmatch(sql)
    if match or sql == EVENT_QUERY:
        if parameters:
            raise ValueError("Frozen top-level query unexpectedly has parameters")
        if match:
            sql = "SELECT h,payload FROM %s WHERE h %% ? = ? ORDER BY h" % match.group(1)
        else:
            sql = "SELECT prediction,audit FROM events WHERE ordinal % ? = ? ORDER BY ordinal"
        return sql, (workers, rank)
    return sql, parameters


class _ConnectionProxy:
    def __init__(self, connection, rank, workers):
        self._connection = connection
        self._rank = rank
        self._workers = workers

    def execute(self, sql, parameters=()):
        sql, parameters = partition_query(sql, parameters, self._rank, self._workers)
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name):
        return getattr(self._connection, name)


class SQLiteShardProxy:
    """A module-local facade; the real sqlite3 module is never monkey-patched."""
    def __init__(self, rank, workers):
        self.rank = rank
        self.workers = workers

    def connect(self, database, *args, **kwargs):
        if not kwargs.get("uri") or parse_qs(urlsplit(str(database)).query).get("mode") != ["ro"]:
            raise ValueError("The frozen oracle must open its database read-only")
        return _ConnectionProxy(sqlite3.connect(database, *args, **kwargs), self.rank, self.workers)

    def __getattr__(self, name):
        return getattr(sqlite3, name)


def load_frozen_oracle(path, expected_sha256=FROZEN_ORACLE_SHA256):
    path = Path(path).resolve()
    if expected_sha256 != FROZEN_ORACLE_SHA256 or file_sha256(path) != expected_sha256:
        raise ValueError("Frozen oracle source SHA-256 differs")
    name = "v2v_frozen_fresh_state_%d" % os.getpid()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if module.ATOL != 1e-8 or module.RTOL != 1e-8:
        raise ValueError("Frozen numerical tolerances differ")
    return module


def _prediction_counts(connection):
    try:
        rows = list(connection.execute(
            "SELECT ordinal,json_array_length(prediction,'$.predictions'),"
            "json_type(prediction,'$.predictions') FROM events ORDER BY ordinal"
        ))
        if any(kind != "array" for _, _, kind in rows):
            raise ValueError("Invalid serialized prediction array")
        rows = [(ordinal, count) for ordinal, count, _ in rows]
    except sqlite3.OperationalError as error:
        if "no such function: json_array_length" not in str(error).lower():
            raise
        rows = []
        for ordinal, text in connection.execute("SELECT ordinal,prediction FROM events ORDER BY ordinal"):
            doc = json.loads(text)
            if not isinstance(doc, dict) or not isinstance(doc.get("predictions"), list):
                raise ValueError("Invalid serialized prediction array")
            rows.append((ordinal, len(doc["predictions"])))
    for ordinal, count in rows:
        if type(ordinal) is not int or ordinal < 0 or type(count) is not int or count < 0:
            raise ValueError("Invalid event ordinal or prediction array length")
    return rows


def expected_coverage(database, workers):
    """Independent read-only row counts, including each deterministic shard."""
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer between 1 and 64")
    db = sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        meta = {key: json.loads(value) for key, value in db.execute("SELECT k,v FROM meta")}
        sequence = meta["sequence_id"]
        if not isinstance(sequence, str) or not sequence:
            raise ValueError("Invalid sequence identity")
        catalog = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='component_catalog'").fetchone()
        components = [row[0] for row in db.execute("SELECT component FROM component_catalog ORDER BY component")] if catalog else [None]
        if any(c is not None and (type(c) is not int or c < 0) for c in components):
            raise ValueError("Invalid component identity")
        state_counts = [0] * workers
        for component in components:
            prefix = "" if component is None else "pc%d_" % component
            query = "SELECT h %% ?,COUNT(*) FROM %sstates GROUP BY h %% ?" % prefix
            for rank, count in db.execute(query, (workers, workers)):
                if type(rank) is not int or not 0 <= rank < workers or type(count) is not int or count < 0:
                    raise ValueError("Invalid state partition")
                state_counts[rank] += count
            minimum = db.execute("SELECT MIN(h) FROM %sstates" % prefix).fetchone()[0]
            if minimum is not None and (type(minimum) is not int or minimum < 0):
                raise ValueError("State handles must be nonnegative integers")
        event_counts = [0] * workers
        prediction_counts = [0] * workers
        event_rows = _prediction_counts(db)
        if len({ordinal for ordinal, _ in event_rows}) != len(event_rows):
            raise ValueError("Duplicate event ordinal")
        for ordinal, count in event_rows:
            rank = ordinal % workers
            event_counts[rank] += 1
            prediction_counts[rank] += count
        if any(n == 0 for n in state_counts) or any(n == 0 for n in event_counts):
            raise ValueError("A shard would be empty; select fewer workers without relaxing the frozen oracle")
        return dict(sequence=sequence, states=sum(state_counts), events=sum(event_counts),
                    predictions=sum(prediction_counts), states_by_rank=state_counts,
                    events_by_rank=event_counts, predictions_by_rank=prediction_counts,
                    component_count=len(components))
    finally:
        db.close()


def aggregate_shards(shards, expected, workers, database_sha256):
    if type(workers) is not int or workers < 1 or len(shards) != workers:
        raise ValueError("Missing shard results")
    ranks = [record.get("rank") for record in shards]
    if any(type(rank) is not int for rank in ranks) or sorted(ranks) != list(range(workers)):
        raise ValueError("Shard ranks are duplicated, missing or invalid")
    totals = dict(states=0, events=0, predictions=0, max_abs_error=0.0)
    for record in shards:
        rank = record["rank"]
        if type(record.get("workers")) is not int or record["workers"] != workers or record.get("shard_only") is not True:
            raise ValueError("Shard execution identity differs")
        result = record.get("result")
        if not isinstance(result, dict) or set(result) != RESULT_FIELDS:
            raise ValueError("Unexpected frozen result fields")
        if result["sequence"] != expected["sequence"] or result["database_sha256"] != database_sha256:
            raise ValueError("Shard source identity differs")
        if result["atol"] != 1e-8 or result["rtol"] != 1e-8:
            raise ValueError("Shard tolerances differ")
        for field, value in (("stored_states_and_chosen_outputs_checked", True),
                             ("identity_search_and_partition_bound_acceptance", False),
                             ("paper_performance_complete", False)):
            if result[field] is not value:
                raise ValueError("Shard acceptance flags differ")
        for field in ("states", "events", "predictions"):
            value = result[field]
            if type(value) is not int or value < 0 or value != expected[field + "_by_rank"][rank]:
                raise ValueError("Shard %s coverage differs" % field)
            totals[field] += value
        error = result["max_abs_error"]
        if isinstance(error, bool) or not isinstance(error, (float, int)) or not math.isfinite(error) or error < 0:
            raise ValueError("Invalid shard numerical error")
        totals["max_abs_error"] = max(totals["max_abs_error"], error)
    if any(totals[field] != expected[field] for field in ("states", "events", "predictions")):
        raise ValueError("Whole-unit row coverage differs")
    return dict(sequence=expected["sequence"], database_sha256=database_sha256, **totals,
                atol=1e-8, rtol=1e-8, stored_states_and_chosen_outputs_checked=True,
                identity_search_and_partition_bound_acceptance=False, paper_performance_complete=False)


def _initialize_worker(progress_queue):
    global _PROGRESS_QUEUE
    _PROGRESS_QUEUE = progress_queue
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def _verify_worker(database, database_sha256, oracle_path, oracle_sha256, rank, workers,
                   blas_inspector_module):
    if sys.flags.optimize or not __debug__:
        raise RuntimeError("Frozen oracle assertions must remain enabled")
    start, cpu = time.monotonic(), time.process_time()
    module = load_frozen_oracle(oracle_path, oracle_sha256)
    if any(os.environ.get(name) != "1" for name in THREAD_VARIABLES):
        raise ValueError("Worker thread environment differs")
    inspector = importlib.import_module(blas_inspector_module)
    pools = inspector.inspect_numpy_blas(module.np)
    if not pools or any(not pool.get("interfaces") for pool in pools):
        raise ValueError("Worker BLAS threads could not be observed")
    if any(type(interface.get("threads")) is not int or interface["threads"] != 1
           for pool in pools for interface in pool["interfaces"]):
        raise ValueError("Worker BLAS is not single-threaded")
    if workers > 1:
        module.sqlite3 = SQLiteShardProxy(rank, workers)

    def progress(row):
        _PROGRESS_QUEUE.put(dict(kind="fresh_state_shard_progress", rank=rank, workers=workers,
                                 shard_only=True, pid=os.getpid(), progress=row,
                                 cpu_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-start))

    _PROGRESS_QUEUE.put(dict(kind="fresh_state_shard_started", rank=rank, workers=workers,
                             shard_only=True, pid=os.getpid()))
    result = module.verify_database(database, database_sha256, progress)
    if any(os.environ.get(name) != "1" for name in THREAD_VARIABLES) or inspector.inspect_numpy_blas(module.np) != pools:
        raise ValueError("Worker thread configuration changed during verification")
    return dict(rank=rank, workers=workers, shard_only=True, pid=os.getpid(), result=result,
                cpu_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-start,
                thread_environment={name: os.environ[name] for name in THREAD_VARIABLES},
                numpy_version=module.np.__version__, oracle_sha256=oracle_sha256,
                BLAS=pools, blas_inspector_module=blas_inspector_module,
                blas_inspector_sha256=file_sha256(inspector.__file__))


def _abort_owned_workers(executor):
    # Python 3.12 has no public terminate_workers(). Only this executor's own
    # children are stopped after a failure; unrelated live tasks are untouched.
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=3)
        if process.is_alive():
            process.kill()
            process.join(timeout=3)


def verify_parallel(database, expected_sha256, oracle_path,
                    oracle_sha256=FROZEN_ORACLE_SHA256, workers=4, progress=None,
                    blas_inspector_module="runtime_readonly"):
    """Return (unchanged-oracle result schema, separate execution evidence).

    workers=1 executes the original verify_database without a SQLite facade.
    A worker/coverage failure raises, so no whole-unit passing result is returned.
    """
    start = time.monotonic()
    if sys.flags.optimize or not __debug__:
        raise RuntimeError("Frozen oracle assertions must remain enabled")
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("workers must be an integer between 1 and 64")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("Invalid database SHA-256")
    if not isinstance(blas_inspector_module, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", blas_inspector_module):
        raise ValueError("Invalid BLAS inspector module")
    database, oracle_path = Path(database).resolve(), Path(oracle_path).resolve()
    if oracle_sha256 != FROZEN_ORACLE_SHA256 or file_sha256(oracle_path) != oracle_sha256:
        raise ValueError("Frozen oracle source SHA-256 differs")
    if file_sha256(database) != expected_sha256:
        raise ValueError("Input database SHA-256 differs")
    expected = expected_coverage(database, workers)
    context = multiprocessing.get_context("spawn")
    collected = []
    with context.Manager() as manager:
        queue = manager.Queue()
        latest_cpu = {}
        latest_states = {}

        def drain():
            while True:
                try:
                    event = queue.get_nowait()
                except Empty:
                    return
                rank = event["rank"]
                latest_cpu[rank] = max(latest_cpu.get(rank, 0.0), event.get("cpu_seconds", 0.0))
                latest_states[rank] = max(latest_states.get(rank, 0), event.get("progress", {}).get("states", 0))
                event["cumulative_worker_CPU_seconds"] = sum(latest_cpu.values())
                event["aggregate_states_observed"] = sum(latest_states.values())
                if progress is not None:
                    progress(event)

        executor = ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                       initializer=_initialize_worker, initargs=(queue,))
        try:
            pending = {executor.submit(_verify_worker, str(database), expected_sha256,
                                       str(oracle_path), oracle_sha256, rank, workers, blas_inspector_module)
                       for rank in range(workers)}
            while pending:
                done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                drain()
                for future in done:
                    collected.append(future.result())
            executor.shutdown(wait=True)
            drain()
        except BaseException:
            _abort_owned_workers(executor)
            executor.shutdown(wait=True, cancel_futures=True)
            raise
    if file_sha256(database) != expected_sha256:
        raise ValueError("Database changed during verification")
    result = aggregate_shards(collected, expected, workers, expected_sha256)
    collected.sort(key=lambda row: row["rank"])
    evidence = dict(kind="V2V_fresh_state_multicore_execution_candidate_v1", workers=workers,
                    start_method="spawn", selector="state_handle_mod_and_event_ordinal_mod",
                    source_sha256=file_sha256(__file__), oracle_sha256=oracle_sha256,
                    database_sha256=expected_sha256, independent_row_coverage=expected,
                    rank_coverage_complete=True, shards=collected,
                    wall_seconds=time.monotonic()-start,
                    CPU_seconds=sum(row["cpu_seconds"] for row in collected),
                    process_ids=sorted({row["pid"] for row in collected}),
                    workers_used=len({row["pid"] for row in collected}),
                    per_process_blas_threads=1, original_oracle_file_modified=False,
                    per_process_blas_threads_verified=True,
                    blas_inspector_module=blas_inspector_module,
                    formal_same_resource_measurement=False, full_tracker_accepted=False)
    return result, evidence
