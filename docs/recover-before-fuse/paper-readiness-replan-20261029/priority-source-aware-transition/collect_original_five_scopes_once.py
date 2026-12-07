"""Read back a completed five-scope supplement without rerunning numerics."""
from pathlib import Path
import argparse
import datetime
import json

import run_original_five_scopes_once as entry


def collect(out):
    contract = entry.prepare_contract()
    assert out.is_dir() and out.is_absolute() and out.is_relative_to(entry.BASE)
    assert not (out / 'failure.json').exists()
    terminal = json.loads((out / 'process-exit.json').read_bytes())
    assert terminal['exit_code'] == 0
    assert terminal['entry'] == entry.ref(entry.__file__)
    completion_ref = entry.ref(out / 'completion.json')
    completed = entry.read_ref(completion_ref)
    assert completed['kind'] == 'teacher3407_original_five_scope_single_sequence_execution_v1'
    assert completed['entry'] == entry.ref(entry.__file__)
    assert completed['sequence_id'] == '0087' and completed['events'] == 20
    assert completed['scope_order'] == list(entry.ORDER)
    assert completed['all_five_numeric_checks_passed'] is True
    assert completed['source_headers_rewritten'] is False
    assert completed['full46_teacher_admitted'] is completed['priority_training_admitted'] is False
    assert completed['sources'] == contract['sources']
    assert completed['existing_target_report'] == contract['target_report']
    assert completed['input_archive'] == contract['archive']
    assert completed['original_source_task'] == contract['sequence']['source_task']
    assert completed['database']['sha256'] == contract['sequence']['database']['sha256']
    assert completed['database']['bytes'] == contract['sequence']['database']['bytes']
    assert entry.ref(completed['database']['path']) == completed['database']
    source = entry.read_ref(completed['source_readback'])
    assert source['database'] == completed['database'] and source['archive'] == contract['archive']
    assert source['members'] == {r['path']: r for r in contract['row']['storage']['members']}
    assert source['original_metadata_and_all_database_bytes_unchanged'] is True
    cache = entry.read_ref(completed['cache_readback'])
    assert cache['binding'] == contract['cache']['cache_constructor_binding']
    assert cache['all_sequence_cache_member_bytes_read_back'] is True
    assert cache['original_cache_frame_per_read_SHA_checks_retained'] is True
    cache_files = cache['raw_sequence_members']
    assert cache_files and len(cache_files) == len({r['path'] for r in cache_files}) == cache['raw_member_count']
    assert sum(r['bytes'] for r in cache_files) == cache['raw_member_bytes']
    registered = entry.read_ref(contract['cache']['cache_member_inventory'])
    index = {r['path']: r for r in registered['members']}
    for record in cache_files:
        assert record == {k: index[record['path']][k] for k in ('path', 'bytes', 'sha256')}
        assert entry.ref(record['path']) == record
    for record in cache['original_constructor_inputs']:
        assert entry.ref(record['path']) == record
    start = entry.read_ref(completed['attempt_start'])
    assert start['entry'] == completed['entry'] and start['sources'] == completed['sources']
    assert start['scope'] == list(entry.ORDER) and start['numeric_tolerances'] == [1e-8, 1e-8]
    assert start['target_trajectory_rerun'] is start['live_task_mutations'] is start['automatic_retry'] is False
    assert entry.ref(completed['progress']['path']) == completed['progress']
    assert tuple(completed['stages']) == entry.ORDER
    values = {}
    for name, stage in completed['stages'].items():
        assert stage['report']['path'] == str(out / (name + '.json'))
        values[name] = entry.read_ref(stage['report'])
        assert stage['wall_seconds'] >= 0 and stage['CPU_seconds'] >= 0
        before = datetime.datetime.fromisoformat(stage['started'])
        after = datetime.datetime.fromisoformat(stage['finished'])
        assert before.tzinfo is not None and after >= before
    target = entry.read_ref(contract['target_report'])
    entry.validate_results(values, contract['sequence'], contract['request'], target)
    output_files = [entry.ref(p) for p in sorted(out.iterdir()) if p.is_file()]
    receipt = dict(kind='teacher3407_single_sequence_five_scope_complete_readback_v1', at=entry.now(),
        sequence_id='0087', original_source_task=completed['original_source_task'],
        original_archive=completed['input_archive'], original_database=completed['database'],
        entry=completed['entry'], collector=entry.ref(__file__), completion=completion_ref,
        process_exit=entry.ref(out/'process-exit.json'), complete_attempt_files=output_files,
        five_scopes_completed_in_original_order=True, original_semantic_ATOL_RTOL=[1e-8, 1e-8],
        original_factor_ATOL_RTOL=[1e-4, 1e-4], original_report_headers_unchanged=True,
        existing_target_trajectory_factor_report=contract['target_report'],
        six_scope_numeric_coverage_for_this_sequence=True,
        counts=dict(events=20, observations=values['causal']['observations'],
                    labels=17307, factors=442, states=values['fresh_state']['states'],
                    predictions=values['fresh_state']['predictions']),
        measured=dict(started=completed['started'], numerical_started=completed['numerical_started'],
                      finished=completed['finished'], wall_seconds=completed['wall_seconds'],
                      CPU_seconds=completed['CPU_seconds'], scopes=completed['stages']),
        full46_teacher_admitted=False, priority_training_admitted=False, paper_readiness=False,
        source_and_collection_join_still_required_before_training=True,
        remaining=['The other 45 sequences require their missing five scopes.',
                   'Preserve and join full native provenance and all scopes in the source-aware consumer.',
                   'Complete cohort and training gates; one sequence is not a 46-sequence acceptance.'])
    path = out / 'complete-five-scope-readback.json'
    entry.write(path, receipt)
    print(json.dumps(dict(receipt=entry.ref(path), counts=receipt['counts'],
        wall_seconds=completed['wall_seconds'], CPU_seconds=completed['CPU_seconds'],
        full46_teacher_admitted=False), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    collect(parser.parse_args().output.absolute())
