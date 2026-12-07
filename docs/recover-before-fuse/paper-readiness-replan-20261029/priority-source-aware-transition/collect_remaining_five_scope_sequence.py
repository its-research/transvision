"""Complete byte readback of one remaining sequence's five original scopes."""
from pathlib import Path
import argparse
import json

import run_remaining_five_scope_sequence_once as runner

e = runner.original


def collect(out):
    assert out.is_absolute() and out.is_dir() and out.is_relative_to(e.BASE)
    assert not (out/'failure.json').exists()
    completion_ref = e.ref(out/'completion.json')
    completed = e.read_ref(completion_ref)
    assert completed['kind'] == 'teacher3407_remaining_sequence_five_scopes_execution_v1'
    sequence = completed['sequence_id']
    context = runner.prepare(sequence)
    terminal_ref = e.ref(out/'process-exit.json')
    terminal = e.read_ref(terminal_ref)
    assert terminal['exit_code'] == 0 and terminal['entry'] == e.ref(runner.__file__)
    assert completed['entry'] == e.ref(runner.__file__)
    assert completed['original_IO_entry'] == e.ref(e.__file__)
    assert completed['scope_order'] == list(e.ORDER) and tuple(completed['stages']) == e.ORDER
    assert completed['all_five_numeric_checks_passed'] is True
    for key in ('target_trajectory_factor_joined','six_scope_numeric_coverage_for_this_sequence',
                'full46_teacher_admitted','priority_training_admitted','paper_readiness',
                'source_headers_rewritten','automatic_retry'):
        assert completed[key] is False
    assert completed['events'] == context['sequence']['expected_events']
    assert completed['original_observation_rows'] == context['expected_observations']
    assert completed['sources'] == context['sources']
    assert completed['input_archive'] == context['archive']
    assert completed['original_source_task'] == context['sequence']['source_task']
    assert completed['database']['bytes'] == context['sequence']['database']['bytes']
    assert completed['database']['sha256'] == context['sequence']['database']['sha256']
    assert e.ref(completed['database']['path']) == completed['database']
    source = e.read_ref(completed['source_readback'])
    assert source['archive'] == context['archive'] and source['database'] == completed['database']
    assert source['members'] == {r['path']:r for r in context['row']['storage']['members']}
    assert source['original_metadata_and_all_database_bytes_unchanged'] is True
    cache = e.read_ref(completed['cache_readback'])
    assert cache['binding'] == context['cache']['cache_constructor_binding']
    assert cache['all_sequence_cache_member_bytes_read_back'] is True
    assert cache['original_frame_per_read_SHA_checks_retained'] is True
    cache_files = cache['raw_sequence_members']
    assert cache_files and len(cache_files) == len({r['path'] for r in cache_files}) == cache['raw_member_count']
    assert sum(r['bytes'] for r in cache_files) == cache['raw_member_bytes']
    inventory = e.read_ref(context['cache']['cache_member_inventory'])
    index = {r['path']:r for r in inventory['members']}
    for record in cache_files:
        assert record == {k:index[record['path']][k] for k in ('path','bytes','sha256')}
        assert e.ref(record['path']) == record
    assert cache['original_constructor_inputs'] == context['cache']['constructor_read_files']
    for record in cache['original_constructor_inputs']:
        assert e.ref(record['path']) == record
    start = e.read_ref(completed['attempt_start'])
    assert start['sequence_id'] == sequence and start['selected_sequence'] == context['sequence']
    assert start['entry'] == completed['entry'] and start['sources'] == completed['sources']
    assert start['scope'] == list(e.ORDER) and start['numeric_tolerances'] == [1e-8,1e-8]
    assert start['target_trajectory_rerun'] is start['remote_task_mutations'] is start['automatic_retry'] is False
    assert e.ref(completed['progress']['path']) == completed['progress']
    values = {}
    for name, stage in completed['stages'].items():
        assert stage['report']['path'] == str(out/(name+'.json'))
        assert stage['wall_seconds'] >= 0 and stage['CPU_seconds'] >= 0
        values[name] = e.read_ref(stage['report'])
    runner.validate(values,context)
    receipt = dict(kind='teacher3407_remaining_sequence_five_scope_complete_readback_v1',at=e.now(),
        sequence_id=sequence,events=completed['events'],observations=context['expected_observations'],
        original_archive=completed['input_archive'],original_database=completed['database'],
        original_source_task=completed['original_source_task'],
        entry=completed['entry'],original_IO_entry=completed['original_IO_entry'],collector=e.ref(__file__),
        completion=completion_ref,process_exit=terminal_ref,
        complete_attempt_files=[e.ref(p) for p in sorted(out.iterdir()) if p.is_file()],
        all_five_numeric_checks_completed_and_read_back=True,scope_order=list(e.ORDER),
        original_semantic_ATOL_RTOL=[1e-8,1e-8],original_report_headers_unchanged=True,
        numerical_counts={k:{x:v for x,v in r.items() if x in ('events','observations','rows','states','predictions','prefixes','component_decisions')} for k,r in values.items()},
        measured=dict(started=completed['started'],numerical_started=completed['numerical_started'],
            finished=completed['finished'],wall_seconds=completed['wall_seconds'],CPU_seconds=completed['CPU_seconds'],
            scopes=completed['stages']),target_trajectory_factor_joined=False,
        six_scope_numeric_coverage_for_this_sequence=False,full46_teacher_admitted=False,
        priority_training_admitted=False,paper_readiness=False,
        remaining='Join this exact database with separately qualified target/trajectory/factor/native provenance; finish all 46 before training.')
    path=out/'complete-five-scope-readback.json';e.write(path,receipt)
    print(json.dumps(dict(receipt=e.ref(path),sequence_id=sequence,events=completed['events'],
        wall_seconds=completed['wall_seconds'],CPU_seconds=completed['CPU_seconds'],full46_teacher_admitted=False)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path)
    collect(parser.parse_args().output.absolute())
