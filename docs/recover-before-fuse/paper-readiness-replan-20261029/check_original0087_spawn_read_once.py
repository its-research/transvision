"""UNQUALIFIED Linux-only real spawn/read control; requires a direct once grant.

Not a numeric equivalence test, model run, benchmark or task-cutover entry.
The original pool initializer is used unchanged. No verify_candidate calls.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
import time
import traceback

POOL_SHA = 'ed8a8c7bcfc12c415035e94e94c0ff969f775775c6209215caa42bf415c8373d'
NUMERIC_SHA = '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
READER_SHA = '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
DB_SHA = 'c987ee53925324b4d124a26b6d2e7a64776e631bf4972a8615c26d83f95b87db'
REPORT_SHA = '490a578050fa550ca9834a9914667696908108302fb72d6bba1951b795a0a292'
RAW_SHA = '64a24631d844df9cdc192328f37a0625894be405455d053a1c5bec6c2b9c8eeb'
_POOL = None
_BARRIER = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ordinary(path):
    p = Path(path).absolute()
    if not p.is_file() or any(q.is_symlink() for q in (p, *p.parents)):
        raise ValueError('ordinary nonsymlink file required')
    return p


def no_database_sidecars(path):
    p = ordinary(path)
    if any(Path(str(p) + suffix).exists() or Path(str(p) + suffix).is_symlink()
           for suffix in ('-wal', '-shm', '-journal')):
        raise ValueError('standalone immutable compact database required')
    return p


def initialize(pool_path, numeric, reader, database, identity, barrier):
    global _POOL, _BARRIER
    p = ordinary(pool_path)
    if sha(p) != POOL_SHA:
        raise ValueError('original pool SHA')
    sys.path.insert(0, str(p.parent))
    module = importlib.import_module('ordered_teacher_candidate_pool')
    if ordinary(module.__file__) != p:
        raise ValueError('ordinary original pool import identity')
    no_database_sidecars(database)
    module.initialize_worker(numeric, reader, READER_SHA, database, identity, '0087')
    _POOL, _BARRIER = module, barrier


def read_partition(rows):
    # Eight simultaneous partitions must actually reach eight distinct workers.
    _BARRIER.wait(timeout=60)
    started = time.monotonic()
    cpu = time.process_time()
    numeric, reader, db, database, identity, sequence = _POOL._WORKER
    if _POOL.identity(database) != identity:
        raise ValueError('worker input changed')
    checked = []
    for key, size in rows:
        raw = reader.decode(db, key)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != key:
            raise ValueError('full decoded witness byte identity')
        value = json.loads(raw)
        # canonical is JSON serialization, not a numerical oracle.
        if numeric.canonical(value) != raw or value['sequence_id'] != sequence:
            raise ValueError('original canonical same-sequence witness')
        checked.append([key, size])
    if _POOL.identity(database) != identity:
        raise ValueError('worker input changed after reads')
    return {'pid': os.getpid(), 'checked': checked,
            'wall_seconds': time.monotonic() - started,
            'read_CPU_seconds': time.process_time() - cpu,
            'CPU_includes_initialization': False}


def main():
    if sys.platform != 'linux' or not __debug__:
        raise ValueError('Linux with assertions required')
    parser = argparse.ArgumentParser()
    for name in ('grant', 'pool', 'numeric', 'reader', 'database', 'storage-report', 'output'):
        parser.add_argument('--' + name, required=True)
    a = parser.parse_args()
    grant = json.loads(ordinary(a.grant).read_bytes())
    if (grant.get('approved') is not True or
            grant.get('scope') != 'original1337_0087_eight_spawn_full_witness_read_once' or
            type(grant.get('maximum_attempts')) is not int or grant['maximum_attempts'] != 1 or
            grant.get('automatic_retry') is not False or
            grant.get('entry_sha256') != sha(ordinary(__file__))):
        raise ValueError('direct source-bound once grant required')
    out = Path(a.output).absolute()
    if any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError('ordinary new output path')
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    result = {'passed': False, 'at': datetime.datetime.now().astimezone().isoformat(),
              'numeric_or_model_called': False, 'scientific_acceptance': False,
              'speedup_qualified': False, 'task_cutover_authorized': False,
              'automatic_retry': False}
    try:
        paths = {'pool': (a.pool, POOL_SHA), 'numeric': (a.numeric, NUMERIC_SHA),
                 'reader': (a.reader, READER_SHA), 'database': (a.database, DB_SHA),
                 'storage_report': (a.storage_report, REPORT_SHA)}
        for name, (path, digest) in paths.items():
            if sha(ordinary(path)) != digest:
                raise ValueError('original complete SHA: ' + name)
        proof = json.loads(Path(a.storage_report).read_bytes())
        if (proof['source_sha256'] != RAW_SHA or proof['compact_sha256'] != DB_SHA or
                proof['witnesses'] != 2318):
            raise ValueError('independent complete storage identity')
        for key in ('all_original_witness_bytes_independently_equal',
                    'all_original_nonwitness_typed_tables_independently_equal',
                    'schema_and_witness_key_order_preserved', 'source_and_compact_files_preserved'):
            if proof.get(key) is not True:
                raise ValueError('independent storage coverage')
        sys.path.insert(0, str(Path(a.pool).absolute().parent))
        pool = importlib.import_module('ordered_teacher_candidate_pool')
        if ordinary(pool.__file__) != ordinary(a.pool):
            raise ValueError('parent pool import identity')
        no_database_sidecars(a.database)
        identity = pool.identity(a.database)
        with sqlite3.connect(Path(a.database).absolute().as_uri() + '?mode=ro', uri=True) as db:
            rows = db.execute('SELECT sha,raw_bytes FROM priority_probe_witnesses ORDER BY sha').fetchall()
        if len(rows) != 2318 or len({k for k, _ in rows}) != len(rows):
            raise ValueError('complete unique original witness set')
        context = multiprocessing.get_context('spawn')
        barrier = context.Barrier(8)
        with ProcessPoolExecutor(max_workers=8, mp_context=context, initializer=initialize,
                initargs=(str(ordinary(a.pool)), str(ordinary(a.numeric)), str(ordinary(a.reader)),
                          str(ordinary(a.database)), identity, barrier)) as executor:
            futures = [executor.submit(read_partition, rows[i::8]) for i in range(8)]
            workers = [future.result() for future in futures]
        if len({w['pid'] for w in workers}) != 8:
            raise ValueError('eight actual distinct spawn workers required')
        observed = sorted(tuple(row) for worker in workers for row in worker['checked'])
        if observed != rows or pool.identity(a.database) != identity or sha(a.database) != DB_SHA:
            raise ValueError('complete stable witness coverage')
        no_database_sidecars(a.database)
        for _, (path, digest) in paths.items():
            if sha(path) != digest:
                raise ValueError('source changed during control')
        result.update(passed=True, witnesses=len(rows), workers=workers,
                      full_numeric_or_end_to_end_CPU_measured=False)
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        (out / 'failure-traceback.log').write_text(traceback.format_exc())
    result['wall_seconds'] = time.monotonic() - started
    with (out / 'terminal.json').open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != 'workers'}), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
