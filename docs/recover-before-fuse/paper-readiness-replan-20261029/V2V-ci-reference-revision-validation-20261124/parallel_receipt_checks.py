"""Read back the four independent state shards and match them to their frozen sources."""
from prepare_control_census import digest


def check_revised_shards(doc, files, unit):
    binding, execution, result = doc['binding'], doc['parallel_execution'], doc['result']
    expected_sha = {name: digest(value.encode()) for name, value in files.items()}
    assert binding['entry_sha256'] == expected_sha['revised_fresh_driver.py']
    oracle = expected_sha['revised_oracle.py']
    assert binding['revised_oracle_sha256'] == execution['oracle_sha256'] == oracle
    assert execution['source_sha256'] == expected_sha['parallel_fresh_state.py']
    assert binding['trigger_witnesses_verified'] == {34: 209, 43: 32}[unit]
    assert execution['rank_coverage_complete'] is execution['per_process_blas_threads_verified'] is True
    assert execution['workers_used'] == execution['workers'] == 4
    assert execution['database_sha256'] == binding['database_sha256'] == result['database_sha256']
    coverage = execution['independent_row_coverage']
    shards = sorted(execution['shards'], key=lambda s: s['rank'])
    assert [s['rank'] for s in shards] == list(range(4))
    assert len({s['pid'] for s in shards}) == 4
    for rank, shard in enumerate(shards):
        assert shard['workers'] == 4 and shard['shard_only'] is True
        assert shard['oracle_sha256'] == oracle and shard['numpy_version'] == '1.26.4'
        assert shard['blas_inspector_sha256'] == expected_sha['runtime_readonly.py']
        assert shard['result']['database_sha256'] == binding['database_sha256']
        assert shard['result']['sequence'] == result['sequence'] == coverage['sequence']
        for key in ('states','events','predictions'):
            assert shard['result'][key] == coverage[key+'_by_rank'][rank]
    for key in ('states','events','predictions'):
        assert sum(s['result'][key] for s in shards) == result[key] == coverage[key]
