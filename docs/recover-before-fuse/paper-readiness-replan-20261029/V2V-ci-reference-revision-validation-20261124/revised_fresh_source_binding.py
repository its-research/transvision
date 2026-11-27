"""Bind a registered fresh-state result to the database reopened by the join worker."""
import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bind_reopened_database(db, receipt_path, receipt_ref, worker_source, files, reference, unit):
    """The database path in the returned record belongs to this independent readback."""
    from parallel_fresh_state import aggregate_shards, expected_coverage

    assert __debug__ and db.is_absolute() and db.is_file()
    assert receipt_path.stat().st_size == receipt_ref['bytes'] and sha(receipt_path) == receipt_ref['sha256']
    assert receipt_ref['task'] == '30394bff2b934de39901ea67c96eb187'
    assert receipt_ref['key'] == f'unit{unit}-independent-fresh_state'
    # The registered program invokes the driver once per unit and only publishes its successful result.
    assert hashlib.sha256(worker_source.encode()).hexdigest() == '279a1f285a03f0e0705c7e03af55c15852ef300bed42ad6f978385a531ca0a1d'
    doc = json.loads(receipt_path.read_bytes())
    b, e, result = doc['binding'], doc['parallel_execution'], doc['result']
    dbsha = sha(db)
    assert dbsha == b['database_sha256'] == result['database_sha256'] == e['database_sha256']
    assert b['entry_sha256'] == files['revised_fresh_driver.py'] and b['reference_sha256'] == reference
    assert b['kind'] == 'fresh_state' and b['trigger_witnesses_verified'] == {34:209,43:32}[unit]
    assert b['revised_oracle_sha256'] == e['oracle_sha256'] == files['revised_oracle.py']
    assert e['source_sha256'] == files['parallel_fresh_state.py']
    assert e['workers_used'] == e['workers'] == 4 and e['rank_coverage_complete']
    assert e['per_process_blas_threads_verified'] is True
    expected = expected_coverage(db,4)
    assert expected == e['independent_row_coverage']
    assert aggregate_shards(e['shards'],expected,4,dbsha) == result
    assert len({s['pid'] for s in e['shards']}) == 4
    for shard in e['shards']:
        assert shard['oracle_sha256'] == e['oracle_sha256']
        assert shard['blas_inspector_sha256'] == files['runtime_readonly.py']
        assert shard['numpy_version'] == '1.26.4'
        assert len(shard['BLAS']) == 1 and shard['BLAS'][0]['RTLD_NOLOAD'] is True
        pool = shard['BLAS'][0]
        assert pool['sha256'] == '9254d0854dd7615e11de28d771ae408878ca8123a7ac204f21e4cc7a376cc2e5'
        assert pool['interfaces'] and all(i['threads']==1 for i in pool['interfaces'])
    assert sha(db) == dbsha and sha(receipt_path) == receipt_ref['sha256']
    return dict(unit=unit, reopened_database=str(db), database_sha256=dbsha, numerical_receipt=receipt_ref,
                reference_sha256=reference, per_rank_coverage=expected, executable_sha256=sha(__file__),
                numeric_worker_source_sha256=hashlib.sha256(worker_source.encode()).hexdigest(),
                automatic_retry=False, numerical_result= result)
