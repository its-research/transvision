"""Source-bound pre-event comparability of all existing failed-prefix witnesses.

Reads sealed evidence only. No new replay, model execution, GT matching, or
relaxation of an oracle. Descriptor equality is not proof of equal legal support.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import sqlite3
import tarfile

HERE = Path(__file__).resolve().parent
BASE = Path('/Volumes/Data/test/recover-before-fuse')
DOC = BASE / 'local-workspace/transvision/docs/recover-before-fuse'
OFF = DOC / 'recovery-off-3407-failed-output-readback-20261011'
MAIN = BASE / 'artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407'
SOURCE = HERE / 'join_fixed_witness_to_executed_off_prefix.py'
OUT = HERE / 'all17-existing-recovery-prestate-comparability.json'
PINS = {
    HERE / 'fixed3407-executed-off-prefix-source-join.json': 'dfa60c6b41f27809a37f51be91dc7b94abf7273f2c44323241be36e8db01ae3a',
    OFF / 'registered-byte-readback.json': '4d98cf6b75bd36f8505abe411505d9f6d1ca3156ef860118b24dcf1a8bc2c23e',
    OFF / 'memory-database-integrity-event-reconciliation.json': '61e1c4213e1d671030622695207708c97d491eed7e22847b208eaba8871e3a29',
    OFF / 'main-off-plan-source-comparison.json': 'aacc2198f6ef1cff13925c28aea8816474441104151e0666bd8ff5bed0945d96',
    OFF / 'main-prefix-recovery-provenance-and-geometric-events.json': 'b03dc75662f4fe8632b10b9adfdfec7eb9df038fbf380e23bac8fc1f7916f382',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def fields(audit, names):
    return [{k: c[k] for k in names} for c in sorted(audit['components'], key=lambda c: c['component'])]


def equality(left, right, names):
    a, b = fields(left, names), fields(right, names)
    ba, bb = encoded(a), encoded(b)
    return {'equal_serialized_descriptor': ba == bb,
            'main_sha256': hashlib.sha256(ba).hexdigest(),
            'off_sha256': hashlib.sha256(bb).hexdigest()}


def compare_event(left, right):
    # Includes numerical branch-state hashes and active weights. Policy-only
    # strings are not included in these three comparisons.
    return {
        'active_classes_and_float_weights': equality(left, right, ('component', 'active')),
        'branch_state_hashes': equality(left, right, ('component', 'branches')),
        'selected_class': equality(left, right, ('component', 'output_handle', 'output_sha256')),
        'frontier_descriptors': equality(left, right, ('component', 'frontier')),
    }


def main():
    assert not OUT.exists()
    for path, expected in PINS.items():
        assert sha(path) == expected, str(path)
    # Reuse the existing exact typed row comparer only; no replay imports.
    source_sha = sha(SOURCE)
    assert source_sha == json.loads((HERE / 'fixed3407-executed-off-prefix-source-join.json').read_bytes())['entry_sha256']
    spec = importlib.util.spec_from_file_location('sealed_join_helper', SOURCE)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    registrations = json.loads((OFF / 'registered-byte-readback.json').read_bytes())
    db_identities = json.loads((OFF / 'memory-database-integrity-event-reconciliation.json').read_bytes())
    plan_pairs = json.loads((OFF / 'main-off-plan-source-comparison.json').read_bytes())
    provenance = json.loads((OFF / 'main-prefix-recovery-provenance-and-geometric-events.json').read_bytes())
    assert registrations['task_id'] == '7cd0fdee614e4c92965438a159280d61'
    assert registrations['status'] == 'failed'
    results = []
    raw_sources = {}
    for rank, seq in enumerate(('0000', '0001', '0002', '0004')):
        archive = OFF / f'replay-rank{rank}.tar.gz'
        database = MAIN / f'rank{rank}-unpack/rank-{rank}/{seq}/sequence-0.sqlite'
        plan_path = database.parent / 'plan.json'
        expected = next(r for r in registrations['artifacts'] if r['key'] == f'replay-rank{rank}')
        identity = next(r for r in db_identities['ranks'] if r['sequence_id'] == seq)
        prov = next(r for r in provenance['results'] if r['sequence'] == seq)
        plan_pair = next(r for r in plan_pairs['results'] if r['sequence'] == seq)
        assert not any(p.is_symlink() for path in (archive, database, plan_path) for p in (path, *path.parents))
        assert not any(Path(str(database) + s).exists() for s in ('-wal', '-shm', '-journal'))
        assert sha(archive) == expected['sha256'] and archive.stat().st_size == expected['bytes']
        assert sha(database) == prov['main_database_sha256']
        assert sha(plan_path) == plan_pair['main_plan_sha256']
        raw_sources[str(database)] = prov['main_database_sha256']
        raw_sources[str(archive)] = expected['sha256']
        raw_sources[str(plan_path)] = plan_pair['main_plan_sha256']
        records = prov['prefix_output_class_recovery_records']
        ordinals = sorted({r['recovery']['event_ordinal'] for r in records})
        assert ordinals and min(ordinals) > 0
        main_db = sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)
        try:
            with tarfile.open(archive, 'r:gz') as tar:
                members = tar.getmembers()
                assert len({m.name for m in members}) == len(members)
                def member_bytes(name):
                    member = tar.getmember(f'rank-{rank}/{seq}/' + name)
                    assert member.isfile()
                    return tar.extractfile(member).read()
                original_db = member_bytes('sequence-0.sqlite')
                assert hashlib.sha256(original_db).hexdigest() == identity['database_member_sha256']
                off_db = sqlite3.connect(':memory:')
                off_db.deserialize(original_db)
                del original_db
                off_db.execute('PRAGMA query_only=ON')
                try:
                    assert off_db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
                    off_rows = list(off_db.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal'))
                    assert len(off_rows) == identity['events'] == prov['sealed_events']
                    for filename, index in (('predictions.jsonl', 2), ('audit.jsonl', 3)):
                        sealed = member_bytes(filename).splitlines()
                        assert len(sealed) == len(off_rows)
                        assert all(bytes(row[index]) == line for row, line in zip(off_rows, sealed))
                    main_plan = json.loads(plan_path.read_bytes())
                    off_plan_raw = member_bytes('plan.json')
                    assert hashlib.sha256(off_plan_raw).hexdigest() == plan_pair['off_plan_sha256']
                    off_plan = json.loads(off_plan_raw)
                    for key in ('cache_sha256', 'events_sha256', 'expected_events', 'expected_sequences',
                                'model_binding', 'protocol', 'scorer_signature'):
                        assert main_plan[key] == off_plan[key], key
                    mc, oc = (json.loads(json.dumps(p['configuration'])) for p in (main_plan, off_plan))
                    assert mc.pop('backend') == 'exclusive_root_partition_regions_v1'
                    assert oc.pop('backend') == 'exclusive_event_boundary_recovery_off_v1'
                    assert oc['limits'].pop('recovery_off_version') == 1
                    assert mc == oc
                    paired = []
                    for i in range(max(ordinals) + 1):
                        a = main_db.execute('SELECT ordinal,event_id,prediction,audit FROM events WHERE ordinal=?', (i,)).fetchone()
                        b = off_rows[i]
                        assert a[:2] == b[:2] == (i, b[1])
                        aa, ab = json.loads(a[3]), json.loads(b[3])
                        pa, pb = json.loads(a[2]), json.loads(b[2])
                        assert aa['observation_count'] == ab['observation_count']
                        assert aa['factor_rows_sha256'] == ab['factor_rows_sha256']
                        for key in ('frame_id', 'decision_timestamp_us', 'box_reference_timestamp_us'):
                            assert pa[key] == pb[key]
                        assert [aa[k] for k in ('expansion_budget', 'search_budget', 'action_search_budget')] == [256, 256, 4096]
                        assert [ab[k] for k in ('expansion_budget', 'search_budget', 'action_search_budget')] == [256, 256, 4096]
                        row = {'ordinal': i, 'event_id': a[1], 'frame_id': pa['frame_id'],
                               'prediction_bytes_equal': bytes(a[2]) == bytes(b[2]),
                               'main_audit_sha256': hashlib.sha256(a[3]).hexdigest(),
                               'off_audit_sha256': hashlib.sha256(b[3]).hexdigest(),
                               'descriptors': compare_event(aa, ab),
                               'main_actual_expansions': aa['expansions'],
                               'off_actual_expansions': ab['expansions'],
                               'main_search_steps': aa['search_steps'], 'off_search_steps': ab['search_steps']}
                        paired.append(row)
                    observations, obs_sha = helper.compare_rows(main_db, off_db, 'observations', aa['observation_count'])
                    factors, factor_sha = helper.compare_rows(main_db, off_db, 'potentials', aa['observation_count'])
                    first_divergence = next((r['ordinal'] for r in paired if not r['prediction_bytes_equal']), None)
                    events = []
                    for i in ordinals:
                        prior = paired[i - 1]
                        event_records = [r['recovery'] for r in records if r['recovery']['event_ordinal'] == i]
                        events.append({'ordinal': i, 'frame_id': paired[i]['frame_id'],
                                       'original_provenance_records': event_records,
                                       'all_preceding_predictions_bytes_equal': all(r['prediction_bytes_equal'] for r in paired[:i]),
                                       'previous_prediction_bytes_equal': prior['prediction_bytes_equal'],
                                       'previous_descriptors': prior['descriptors'],
                                       'current_prediction_bytes_equal': paired[i]['prediction_bytes_equal'],
                                       'same_state_single_event_intervention_proven': False})
                    results.append({'sequence': seq, 'rank': rank, 'off_committed_events': len(off_rows),
                                    'off_database_sha256': identity['database_member_sha256'],
                                    'original_recovery_records': len(records), 'unique_recovery_events': len(ordinals),
                                    'first_prediction_divergence_within_checked_prefix': first_divergence,
                                    'prefix_observation_rows_bitwise_equal': observations,
                                    'prefix_observation_typed_sha256': obs_sha,
                                    'prefix_factor_rows_bitwise_equal': factors,
                                    'prefix_factor_typed_sha256': factor_sha,
                                    'checked_prefix_events': paired, 'recovery_events': events})
                finally:
                    off_db.close()
        finally:
            main_db.close()
        print(json.dumps({'sequence': seq, 'recovery_events_compared': len(ordinals),
                          'first_prediction_divergence': first_divergence}), flush=True)
    assert sum(x['unique_recovery_events'] for x in results) == 17
    assert sum(x['original_recovery_records'] for x in results) == 20
    assert sha(SOURCE) == source_sha
    for path, expected in {**PINS, **{Path(k): v for k, v in raw_sources.items()}}.items():
        assert sha(path) == expected, str(path)
    all_events = [e for r in results for e in r['recovery_events']]
    result = {'at': datetime.datetime.now().astimezone().isoformat(), 'entry_sha256': sha(Path(__file__)),
              'kind': 'existing_sealed_recovery_event_prestate_comparability',
              'source_sha256': {str(k): v for k, v in PINS.items()}, 'raw_source_sha256': raw_sources,
              'typed_row_helper_sha256': source_sha, 'all_original_20_records_17_events_included': True,
              'all_off_audit_and_prediction_lines_bound_to_original_archived_sqlite': True,
              'same_bound_model_input_schedule_and_original_budget': True, 'results': results,
              'summary': {'events': len(all_events),
                          'all_preceding_predictions_equal': sum(e['all_preceding_predictions_bytes_equal'] for e in all_events),
                          'previous_prediction_equal': sum(e['previous_prediction_bytes_equal'] for e in all_events),
                          'previous_active_descriptors_equal': sum(e['previous_descriptors']['active_classes_and_float_weights']['equal_serialized_descriptor'] for e in all_events),
                          'previous_branch_state_descriptors_equal': sum(e['previous_descriptors']['branch_state_hashes']['equal_serialized_descriptor'] for e in all_events),
                          'previous_frontier_descriptors_equal': sum(e['previous_descriptors']['frontier_descriptors']['equal_serialized_descriptor'] for e in all_events),
                          'current_prediction_equal': sum(e['current_prediction_bytes_equal'] for e in all_events)},
              'scope': 'Four failure-selected original prefixes. Complete numerical/legal support equivalence is not inferred from audit projections. A different frontier descriptor may reflect representation, and by itself does not prove different membership.',
              'same_state_single_event_intervention_proven': False, 'causal_or_physical_quality_benefit_proven': False,
              'formal_metrics_or_same_resource_comparison': False, 'full_F_H_or_A_K_accepted': False,
              'new_model_replay_GT_matching_or_task_modification': False}
    with OUT.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'output': str(OUT), 'sha256': sha(OUT), 'summary': result['summary']}))


if __name__ == '__main__':
    main()
