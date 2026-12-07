"""Independent stdlib heap-policy evidence; original batch/RNG gates also required."""
import json
import math

TORCH_SOURCES = {
    'worker.py': 'b26d4ac14046f126fed233350527a3b6c03603099214cf1c53fa7dd75ab2a222',
    'dataloader.py': '5c02829ff307f03d3fc25437487c1ab9395df879bac57eaaeb9be7032d8acf2e',
    'fetch.py': '46c5024297c8c3b65d9665a6f5af537195b8bb8a6f9af84fb2f7195ab1ab76c2',
}


def strict(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            assert key not in result, 'duplicate evidence key'
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def validate_heap_files(result, files, pins):
    expected_gate = dict(Torch_version='1.13.0+cu116', source_pins=TORCH_SOURCES,
                         worker_info_before_initializer=True, initializer_before_factory=True,
                         numerical_or_pipeline_qualified=False)
    assert result['heap_Torch_source_gate_before'] == result['heap_Torch_source_gate_after'] == expected_gate
    sources = pins['sources']
    assert set(sources) == {'fork_gc_lifecycle.py', 'gc_native_loader.py', 'qualified_native_loader.py',
                           'lossless_image_loader.py', 'compare_frozen_pipeline_boundary.py',
                           'fused_prefix.py', 'readonly_memory_attribution.py',
                           'run_gc_fork_pipeline_control.py', 'fetch_heap_release.py',
                           'heap_gc_native_loader.py', 'torch113_source_gate.py'}
    assert len(result['initializer_policy_records']['candidate']) == 16
    original = {(r['side'], r['rank']): r for r in result['initializer_policy_records']['candidate']}
    assert set(original) == {(s, r) for s in ['vehicle-side', 'infrastructure-side'] for r in range(8)}
    expected = set()
    installs = 0
    for (side, rank), group in original.items():
        root = 'candidate/%s/sampler-rank-%d/' % (side, rank)
        assert len(group['records']) == 24
        workers = {w['worker_id']: w for w in group['records']}
        assert set(workers) == set(range(24))
        trace = [strict(line) for line in files[root + 'transport-rank-%d.jsonl' % rank].splitlines()]
        delivered = {row['worker_id'] for row in trace if row['phase'] == 'native_complete_batch_transport_verified'}
        assert delivered and delivered <= set(workers)
        observed_fetches = set()
        for wid, worker in workers.items():
            name = root + 'heap-install-rank-%d-id-%d.json' % (rank, wid)
            expected.add(name)
            row = strict(files[name])
            assert row['kind'] == 'child_original_fetch_then_glibc_trim_unqualified_v1'
            for key, value in [('rank', rank), ('worker_id', wid), ('workers', 24),
                               ('pid', worker['pid']), ('parent_pid', worker['parent_pid'])]:
                assert type(row[key]) is int and row[key] == value
            assert row['original_factory_forwarding_enabled'] is True and row['parent_patch'] is False
            assert row['model_or_full_pipeline_qualified'] is False and row['model_or_optimizer_modified'] is False
            assert row['original_initializer_completed_once'] is True
            assert row['original_initializer_RNG'] == row['after_heap_installation_RNG'] == worker['after_original_initializer_rng_sha256']
            assert row['heap_source_SHA256'] == sources['heap_gc_native_loader.py']['sha256']
            assert row['fetch_source_SHA256'] == sources['fetch_heap_release.py']['sha256']
            assert row['Torch_version'] == '1.13.0+cu116'
            installs += 1
            name = root + 'heap-fetch-rank-%d-id-%d.jsonl' % (rank, wid)
            if name not in files:
                continue
            expected.add(name)
            rows = [strict(line) for line in files[name].splitlines()]
            assert 1 <= len(rows) <= 2
            observed_fetches.add(wid)
            for call, value in enumerate(rows, 1):
                assert value['kind'] == 'original_fetch_completed_then_heap_release_v1'
                assert value['fetch_calls'] == call and type(value['fetch_calls']) is int
                assert type(value['trim_result']) is int and value['trim_result'] in (0, 1)
                for key, wanted in [('rank', rank), ('worker_id', wid), ('pid', worker['pid']), ('parent_pid', worker['parent_pid'])]:
                    assert type(value[key]) is int and value[key] == wanted
                assert value['output_object_not_changed'] is True and value['memory_benefit_not_inferred'] is True
                for memory in [value['memory']['before'], value['memory']['after']]:
                    assert memory['pid'] == worker['pid']
                    assert memory['simultaneous_family_memory_total'] is False
                    if memory['available']:
                        assert memory['identity']['pid'] == worker['pid'] and memory['identity']['parent_pid'] == worker['parent_pid']
                        assert type(memory['identity']['start_ticks']) is int and memory['identity']['start_ticks'] > 0
                        initial = worker['own_memory'].get('PSS_USS_own_process', {})
                        if initial.get('available') is True:
                            assert memory['identity']['start_ticks'] == initial['identity']['start_ticks']
                        for key in ['PSS_bytes', 'USS_bytes']:
                            number = memory[key]
                            assert type(number) in (int, float) and math.isfinite(number) and number >= 0
                    else:
                        assert memory['PSS_bytes'] is None and memory['USS_bytes'] is None
        assert delivered <= observed_fetches, 'every delivered batch worker must complete its heap hook'
    assert installs == 384
    return expected
