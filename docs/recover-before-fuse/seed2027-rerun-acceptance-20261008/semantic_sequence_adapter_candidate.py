"""Invoke all five admitted oracles unchanged; no transport, launch or cleanup.

Caller must bind the original input/recipe and full rank bytes before this entry.
A successful result is per-sequence scope, never whole-forest or paper acceptance.
"""
import hashlib
import json
from pathlib import Path

ORDER = ('runtime_raw_cache203_context', 'structure', 'causal', 'fresh_state',
         'conditional_action_search')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_sequence(database, expected, *, admission, oracles, observer):
    """No receipt or scratch deletion occurs here, including on failure."""
    assert set(oracles) == set(ORDER)
    assert type(expected['events']) is int and expected['events'] > 0
    assert type(expected['nodes']) is int and expected['nodes'] >= 0
    sid, digest = expected['sequence_id'], expected['database_sha256']
    path = Path(database)
    assert path.is_file() and not path.is_symlink() and sha(path) == digest
    assert sid in admission.events and len(admission.events[sid]) == expected['events']
    results = {}
    for name in ORDER:
        phase = name + ':' + sid
        counters = {'events': 0, 'states': 0}
        active = {'events'}
        observer(dict(stage=phase + ':events', completed=0, unit='verified_events'))

        def progress(value):
            # Frozen fresh-state callbacks expose states and events independently.
            # A periodic timer never counts as actual work.
            for key, field in (('events', 'completed_events' if 'completed_events' in value else 'events'),
                               ('states', 'states')):
                if field not in value:
                    continue
                count = value[field]
                assert type(count) is int and count >= counters[key]
                if key not in active:
                    observer(dict(stage=phase + ':' + key, completed=0, unit='verified_' + key))
                    active.add(key)
                counters[key] = count
                observer(dict(stage=phase + ':' + key, completed=count, unit='verified_' + key))

        oracle = oracles[name]
        if name == 'runtime_raw_cache203_context':
            result = oracle(path, digest, admission, progress=progress)
        elif name == 'causal':
            # This frozen oracle has no progress callback. Keep ETA unknown and
            # last actual progress unset until it returns; never invent counters.
            result = oracle(path, digest)
        else:
            result = oracle(path, digest, progress)
        assert result['events'] == expected['events']
        if 'sequence_id' in result:
            assert result['sequence_id'] == sid
        if name == 'runtime_raw_cache203_context':
            assert result['rows'] == expected['nodes']
            assert result['complete_original_sequence'] is True
            assert result['all_203_features_and_world_state_values_bound_to_raw_cache'] is True
            assert result['all_contexts_bound_to_exact_first_arrival_history'] is True
        if name == 'causal':
            assert result['observations'] == expected['nodes']
        progress({'events': result['events'], **({'states': result['states']} if name == 'fresh_state' else {})})
        for key in sorted(active):
            observer(dict(stage=phase + ':' + key, completed=counters[key],
                          unit='verified_' + key, outcome='completed'))
        results[name] = result
    assert sha(path) == digest, 'database changed during independent checks'
    return dict(sequence_id=sid, database_sha256=digest, **results,
                all_five_frozen_oracles_returned=True,
                full_forest_accepted=False, paper_performance_complete=False)
