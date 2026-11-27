"""Prepared worker adapter; not installed in an active numerical task.

Caller must pin this module, cache module, original pool and all frozen inputs.
This adapter preserves the original job/result protocol and numerical function.
"""
import hashlib
import importlib
from pathlib import Path
import sys

_POOL = None
_CACHE = None
POOL_SHA = '31617282a9439c93d955ca36c29cebdb186b3e7c52665a97809c6a1e6ab1c867'
CACHE_SHA = '91ac4f6bfbb1989038cc9438dcdea92a5a9cddacee64f7c15b5a57582f4c28d0'


def pinned_module(name, digest):
    module = importlib.import_module(name)
    path = Path(module.__file__)
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Worker module source identity mismatch')
    return module


def initialize_worker(pool_name, cache_name, cache_capacity, *original_args):
    global _POOL, _CACHE
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux with assertions required')
    _POOL = _CACHE = None
    pool = pinned_module(pool_name, POOL_SHA)
    cache_module = pinned_module(cache_name, CACHE_SHA)
    pool.initialize_worker(*original_args)
    numeric, reader, db, database, db_identity, sequence = pool._WORKER

    def load_bytes(key):
        row = db.execute('SELECT raw_bytes FROM priority_probe_witnesses WHERE sha=?',
                         (key,)).fetchone()
        pool.require(row is not None, 'worker raw witness exists')
        return reader.decode(db, key), row[0]

    cache = cache_module.WitnessCache(
        sequence=sequence, identity=lambda: pool.identity(database),
        expected_identity=db_identity, load_bytes=load_bytes,
        canonical=numeric.canonical, capacity_bytes=cache_capacity)
    _POOL, _CACHE = pool, cache


def verify_one(job):
    if _POOL is None or _CACHE is None:
        raise ValueError('Qualified worker initialization required')
    pool = _POOL
    numeric, reader, db, database, db_identity, sequence = pool._WORKER
    pool.require(pool.identity(database) == db_identity, 'database stable before candidate')
    index, record, context, config, job_sha = job
    pool.require(hashlib.sha256(pool.canonical([index, record, context, config])).hexdigest()
                 == job_sha, 'candidate input identity')
    refs = set()
    result = numeric.verify_candidate(record, context, config,
                                      lambda key: _CACHE.get(key, refs))
    expected = {record['probe_witness']['before_sha256'],
                record['probe_witness']['after_sha256']}
    pool.require(refs == expected, 'unchanged numeric witness reference coverage')
    pool.require(pool.identity(database) == db_identity, 'database stable after candidate')
    return dict(index=index, input_sha256=job_sha,
                numeric_source_sha256=pool.NUMERIC_SHA,
                witness_refs=sorted(refs), result=result)
