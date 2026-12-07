"""Join unchanged target/trajectory/factor reports with the five other scopes.

This reads completed evidence, never invokes a numerical oracle or model.
Full mode requires exactly the original 46 sequences on both sides. Pilot mode
is explicitly limited to the already qualified0087 and cannot admit a cohort.
Large source-byte readback receipts are reused, not represented as a new scan.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import subprocess
import sys
import time

import run_original_five_scopes_once as original
import run_remaining_five_scope_sequence_once as remaining

HERE = Path(__file__).resolve().parent
PINS = {
    'run_original_five_scopes_once.py': '26dfa3980f4433e9f2f3ca3dfa0b1250b4b205c0ecceba22562265cc64183377',
    'run_remaining_five_scope_sequence_once.py': 'e3fd4977427041a1c776ca9513865ec65a1ce8a8afb73e38fd7c9e6c665c1d26',
    'collect_original_five_scopes_once.py': '56b920b167c072ece2f76a56fdef88c560cf3792b5e1eb532a8721bb66af56ad',
    'collect_remaining_five_scope_sequence.py': '9881811dad18c5d2b005702a32fe5ff59eea1977fe41bea1bdc7cedc6576c329',
}
SOURCE_PINS = 'c75cfe2dc00bd66e817497667adbf80a29f51eace06a4c5c6a16e616e8eab2fa'
PILOT = original.BASE / 'teacher3407-full0087-reference-complete-observation-20261028T0935'
PILOT_RECEIPT_SHA = 'be04f5b63d1cb8afdb8a89be5de33ac500c6be0436cba8d007e61a8b702b8873'


def require_ids(records, expected):
    ids = [r['sequence_id'] for r in records]
    assert len(ids) == len(set(ids)) == len(expected)
    assert set(ids) == set(expected)


def load_contract():
    for name, digest in PINS.items():
        assert original.ref(HERE/name)['sha256'] == digest
    pins_ref = original.ref(HERE/'source-pins.json')
    assert pins_ref['sha256'] == SOURCE_PINS
    pins = original.read_ref(pins_ref)
    context = original.prepare_contract()
    assert context['manifest'] == pins['inputs']['manifest']
    data = original.read_ref(context['manifest'])
    assert len(data['rows']) == len({r['sequence_id'] for r in data['rows']}) == 46
    reference = original.read_ref(context['target_report'])['original_factors']['reference_binding']
    assert reference['reference_rows'] == sum(reference['per_sequence_rows'].values()) == 223355
    join_ref = pins['inputs']['joiner']
    assert original.ref(join_ref['path']) == join_ref
    spec = importlib.util.spec_from_file_location('frozen_target_source_join', join_ref['path'])
    target_join = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(target_join)
    return context, data, pins, reference, target_join


def sequence_context(base, data, reference, sid):
    row = next(r for r in data['rows'] if r['sequence_id'] == sid)
    selected = next(r for r in base['request']['sequences'] if r['sequence_id'] == sid)
    database = next(r for r in row['storage']['members'] if r['path'].endswith('.sqlite'))
    assert selected['database'] == database
    assert selected['source_task'] == row['source_task']
    assert selected['archive_sha256'] == row['archive_sha256']
    assert selected['expected_events'] == row['serialized_counts']['events']
    assert selected['expected_labels'] == row['serialized_counts']['labels']
    archive = dict(path=row['archive_path'], bytes=row['archive_bytes'], sha256=row['archive_sha256'])
    return dict(base, sequence=selected, row=row, archive=archive,
                expected_observations=reference['per_sequence_rows'][sid])


def five_reports(record, context):
    sid = context['sequence']['sequence_id']
    assert record['sequence_id'] == sid
    receipt = original.read_ref(record['receipt'])
    assert not (Path(record['receipt']['path']).parent/'failure.json').exists()
    assert receipt['sequence_id'] == sid
    assert receipt['original_source_task'] == context['sequence']['source_task']
    assert receipt['original_archive'] == context['archive']
    assert receipt['original_database']['sha256'] == context['sequence']['database']['sha256']
    assert receipt['original_database']['bytes'] == context['sequence']['database']['bytes']
    assert receipt['original_semantic_ATOL_RTOL'] == [1e-8, 1e-8]
    assert receipt['original_report_headers_unchanged'] is True
    assert receipt['full46_teacher_admitted'] is receipt['priority_training_admitted'] is False
    pilot = sid == '0087'
    assert receipt['kind'] == ('teacher3407_single_sequence_five_scope_complete_readback_v1' if pilot
        else 'teacher3407_remaining_sequence_five_scope_complete_readback_v1')
    entry_name = 'run_original_five_scopes_once.py' if pilot else 'run_remaining_five_scope_sequence_once.py'
    collector_name = 'collect_original_five_scopes_once.py' if pilot else 'collect_remaining_five_scope_sequence.py'
    assert receipt['entry'] == original.ref(HERE/entry_name)
    assert receipt['collector'] == original.ref(HERE/collector_name)
    assert receipt.get('five_scopes_completed_in_original_order', receipt.get('all_five_numeric_checks_completed_and_read_back')) is True
    completed = original.read_ref(receipt['completion'])
    assert completed['kind'] == ('teacher3407_original_five_scope_single_sequence_execution_v1' if pilot
        else 'teacher3407_remaining_sequence_five_scopes_execution_v1')
    terminal = original.read_ref(receipt['process_exit'])
    assert terminal['exit_code'] == 0 and terminal['entry'] == receipt['entry']
    assert original.ref(terminal['stdout']['path']) == terminal['stdout']
    assert completed['entry'] == receipt['entry'] and completed['sequence_id'] == sid
    assert completed['events'] == context['sequence']['expected_events']
    assert completed['all_five_numeric_checks_passed'] is True
    assert completed['scope_order'] == list(original.ORDER) and tuple(completed['stages']) == original.ORDER
    assert completed['sources'] == context['sources']
    assert completed['original_source_task'] == context['sequence']['source_task']
    assert completed['input_archive'] == receipt['original_archive']
    assert completed['database'] == receipt['original_database']
    for key in ('source_headers_rewritten', 'full46_teacher_admitted', 'priority_training_admitted', 'automatic_retry'):
        assert completed[key] is False
    start = original.read_ref(completed['attempt_start'])
    assert start['entry'] == receipt['entry'] and start['sources'] == context['sources']
    assert start['scope'] == list(original.ORDER) and start['numeric_tolerances'] == [1e-8, 1e-8]
    assert start['target_trajectory_rerun'] is start['automatic_retry'] is False
    assert not start.get('live_task_mutations', start.get('remote_task_mutations'))
    source = original.read_ref(completed['source_readback'])
    assert source['archive'] == receipt['original_archive'] and source['database'] == receipt['original_database']
    assert source['members'] == {r['path']:r for r in context['row']['storage']['members']}
    assert source['original_metadata_and_all_database_bytes_unchanged'] is True
    cache = original.read_ref(completed['cache_readback'])
    assert cache['binding'] == context['cache']['cache_constructor_binding']
    assert cache['all_sequence_cache_member_bytes_read_back'] is True
    assert cache.get('original_frame_per_read_SHA_checks_retained', cache.get('original_cache_frame_per_read_SHA_checks_retained')) is True
    assert cache['original_constructor_inputs'] == context['cache']['constructor_read_files']
    inventory = original.read_ref(context['cache']['cache_member_inventory'])
    members = {r['path']:r for r in inventory['members']}
    records = cache['raw_sequence_members']
    assert len(records) == len({r['path'] for r in records}) == cache['raw_member_count'] > 0
    assert sum(r['bytes'] for r in records) == cache['raw_member_bytes']
    for r in records:
        assert r == {k:members[r['path']][k] for k in ('path', 'bytes', 'sha256')}
    values = {name:original.read_ref(completed['stages'][name]['report']) for name in original.ORDER}
    remaining.validate(values, context)
    # Recheck all saved small evidence bytes. The large original DB was read in
    # full by the pinned execution and collector; do not pretend to rescan it.
    files = receipt['complete_attempt_files']
    assert len(files) == len({r['path'] for r in files})
    by_path = {r['path']:r for r in files}
    required = [receipt['completion'], receipt['process_exit'], completed['source_readback'],
                completed['cache_readback'], completed['attempt_start'], completed['progress'], completed['database']]
    required += [s['report'] for s in completed['stages'].values()]
    for r in required:
        assert by_path[r['path']] == r
    for r in files:
        if r == completed['database']:
            assert Path(r['path']).is_file() and Path(r['path']).stat().st_size == r['bytes']
        else:
            assert original.ref(r['path']) == r
    return receipt, values, completed


def cross_scope(target, values, context, reference):
    selected = context['sequence']
    sid, digest = selected['sequence_id'], selected['database']['sha256']
    assert target['sequence_id'] == sid
    assert target['database_sha256'] == digest
    assert target['archive_sha256'] == selected['archive_sha256']
    assert target['source_task'] == selected['source_task']
    assert target['events'] == selected['expected_events']
    for name in ('numeric', 'trajectory'):
        r = target[name]
        assert r['database_sha256'] == digest and r['events'] == selected['expected_events']
        assert r['labels'] == selected['expected_labels']
        assert r['atol'] == r['rtol'] == 1e-8
    for key in original.TRAJECTORY_FLAGS:
        assert target['trajectory'][key] is True
    factor = target['original_factors']
    assert factor['reference_binding'] == reference
    assert factor['sequence_id'] == sid and factor['database_sha256'] == digest
    assert factor['rows'] == context['expected_observations']
    assert factor['atol'] == factor['rtol'] == 1e-4
    remaining.validate(values, context)
    assert target['trajectory']['observations'] == values['runtime_raw_cache203_context']['rows'] == values['causal']['observations']
    assert target['native_streams']['all_original_streams_and_commit_chains_verified'] is True
    assert target['native_streams']['database_sha256'] == digest
    assert target['native_streams']['events'] == selected['expected_events']
    assert target['native_streams']['labels'] == selected['expected_labels']
    assert target['source_provenance']['exact_source_model_cache_protocol_binding'] is True
    assert target['source_provenance']['source_task'] == selected['source_task']
    assert target['priority_training_admitted'] is target['full46_teacher_accepted'] is False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilot0087', action='store_true')
    mode.add_argument('--complete46', action='store_true')
    ap.add_argument('--five-index', type=Path, required=True)
    ap.add_argument('--five-index-sha256', required=True)
    ap.add_argument('--target-index', type=Path)
    ap.add_argument('--target-index-sha256')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    assert not sys.flags.optimize
    wall, cpu = time.monotonic(), time.process_time()
    base, data, pins, reference, target_join = load_contract()
    five_ref = original.ref(args.five_index)
    assert five_ref['sha256'] == args.five_index_sha256
    five_records = original.read_ref(five_ref)['reports']
    expected = ['0087'] if args.pilot0087 else [r['sequence_id'] for r in data['rows']]
    require_ids(five_records, expected)
    if args.pilot0087:
        assert args.target_index is None and args.target_index_sha256 is None
        receipt_path = PILOT/'complete-pilot0087-readback.json'
        assert original.ref(receipt_path)['sha256'] == PILOT_RECEIPT_SHA
        target_records = [dict(sequence_id='0087', path=str(original.TARGET), sha256=original.TARGET_SHA,
            protocol='restored112_payload_cache', collection_receipt_path=str(receipt_path),
            collection_receipt_sha256=PILOT_RECEIPT_SHA)]
        target_index_ref = None
    else:
        assert args.target_index and args.target_index_sha256
        target_index_ref = original.ref(args.target_index)
        assert target_index_ref['sha256'] == args.target_index_sha256
        target_records = original.read_ref(target_index_ref)['reports']
        require_ids(target_records, expected)
        assert {r['protocol'] for r in target_records} == {'a100_payload_cache', 'restored112_payload_cache'}
    out = args.output.absolute()
    assert out.is_relative_to(original.BASE) and not out.exists() and out.parent.is_dir()
    assert not any(p.is_symlink() for p in (out, *out.parents))
    out.mkdir()
    join_path = Path(pins['inputs']['joiner']['path'])
    if args.pilot0087:
        records_path = out/'original-target-records.json'
        original.write(records_path, target_records)
        target_check = out/'original-target-source-check.json'
        subprocess.run([sys.executable, str(join_path), '--worker', 'restored112_payload_cache',
            '--source', str(target_join.CANDIDATE), '--records', str(records_path),
            '--worker-output', str(target_check)], check=True)
        checked = original.read_ref(original.ref(target_check))
        assert checked['all_original_per_report_assertions_preserved'] == 30
        assert checked['subset']['sequences'] == ['0087']
    else:
        source_join_dir = out/'original-source-bound-target46'
        subprocess.run([sys.executable, str(join_path), '--index', str(args.target_index),
            '--index-sha256', args.target_index_sha256, '--output', str(source_join_dir)], check=True)
        target_check = source_join_dir/'complete46-source-bound-numeric-join.json'
        checked = original.read_ref(original.ref(target_check))
        assert checked['all46_complete_reports_numerically_joined'] is True
        assert checked['all_original_per_report_gates_preserved'] is True
        assert checked['production_source_counts'] == pins['expected']['production_source_counts']
        assert checked['sequences'] == 46 and checked['events'] == 7445
        assert checked['factor_rows'] == 223355 and checked['targets'] == 5560061
    targets = {r['sequence_id']:r for r in target_records}
    joined = []
    for record in five_records:
        sid = record['sequence_id']
        context = sequence_context(base, data, reference, sid)
        receipt, values, completed = five_reports(record, context)
        target = target_join.transport_receipt(targets[sid])
        cross_scope(target, values, context, reference)
        joined.append(dict(sequence_id=sid, source_task=context['sequence']['source_task'],
            database_sha256=context['sequence']['database']['sha256'], archive_sha256=context['sequence']['archive_sha256'],
            events=target['events'], labels=target['numeric']['labels'], factors=target['original_factors']['rows'],
            five_scope_receipt=record['receipt'], target_record=targets[sid],
            original_five_reports={n:completed['stages'][n]['report'] for n in original.ORDER},
            six_scopes_numerically_joined_for_this_exact_database=True))
    assert original.ref(args.five_index) == five_ref
    if target_index_ref:
        assert original.ref(args.target_index) == target_index_ref
    totals = {k:sum(r[k] for r in joined) for k in ('events', 'labels', 'factors')}
    if args.complete46:
        assert totals == dict(events=7445, labels=5560061, factors=223355)
        assert {s:sum(r['source_task']==s for r in joined) for s in pins['expected']['production_source_counts']} == pins['expected']['production_source_counts']
    result = dict(kind='teacher3407_original_six_scope_same_database_join_v1', at=original.now(),
        entry=original.ref(__file__), source_pins=original.ref(HERE/'source-pins.json'),
        five_index=five_ref, target_index=target_index_ref, original_target_source_check=original.ref(target_check),
        sequences=joined, sequence_count=len(joined), totals=totals,
        semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
        all_six_scopes_complete_for_reported_sequences=True,
        complete46_six_scope_numeric_coverage=bool(args.complete46),
        prior_original_database_and_archive_full_byte_readback_reused=True,
        original_database_and_archive_bytes_rescanned_this_join=False,
        report_and_small_evidence_bytes_rehashed=True, original_report_headers_rewritten=False,
        numerical_oracle_reexecuted=False, target_trajectory_reexecuted=False, remote_task_mutations=0,
        priority_training_admitted=False, full_teacher_scientific_acceptance=False, full_A_K_complete=False,
        remaining=['Complete46 six-scope cohort before source-aware serialized-group/training admission.',
                   'Retain original consumer applicability, Linux and publication/execution authorization gates.',
                   'Complete priority selection, independent parameters/ranking/runtime, G/H and isolated resource measurements.'],
        evidence_join_wall_seconds=time.monotonic()-wall, evidence_join_CPU_seconds=time.process_time()-cpu,
        formal_resource_comparison=False)
    original.write(out/'original-six-scope-join.json', result)
    print(json.dumps(dict(report=original.ref(out/'original-six-scope-join.json'), sequences=len(joined),
        totals=totals, complete46_six_scope_numeric_coverage=bool(args.complete46), priority_training_admitted=False)))


if __name__ == '__main__':
    main()
