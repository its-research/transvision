"""Seal two unused complete entries and reconcile their source-backed queue.

No remote admission, staging, numerical execution, or task mutation is performed.
"""
from pathlib import Path
import copy
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent


def ref(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def checked(pin):
    assert ref(pin['path']) == pin
    return json.loads(Path(pin['path']).read_bytes())


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    generated = json.loads((HERE/'prepared-two-source-entries.json').read_bytes())
    assert generated['actual_experiment_calls'] == 0
    prepared = []
    for pin in generated['source_entries']:
        source = checked(pin)
        sid = source['sequence']
        folder = Path(pin['path']).parent
        contract_path = folder/f'first{sid}-complete-cache-candidate-contract.json'
        manifest_path = folder/'candidate-stage-manifest.json'
        contract = json.loads(contract_path.read_bytes())
        manifest = json.loads(manifest_path.read_bytes())
        assert ref(manifest_path) == source['new_manifest']
        controls = json.loads((folder/'source-binding-offline-controls.json').read_bytes())
        once = json.loads((folder/'once-control-and-collection-offline-checks.json').read_bytes())
        storage = json.loads((folder/'actual-storage-and-model-source-controls.json').read_bytes())
        assert controls['passed'] == 26 and once['passed'] == 28
        assert controls['candidate_contract_SHA'] == ref(contract_path)['sha256']
        assert once['manifest_SHA'] == ref(manifest_path)['sha256']
        assert storage['actual_runner_storage_assertions'] == 9 and len(storage['rejected']) == 6
        assert storage['all4_final_model_reference_files_full_SHA_read']
        assert storage[f'sequence{sid}_reference_rows'] == source['factor_rows']
        assert storage['exact_decoded_file_boundary_bytes'] == source['decoded_bytes']
        assert source['candidate19_files_full_SHA_verified'] and len(manifest['files']) == 19
        assert manifest['total_bytes'] == sum(row['bytes'] for row in manifest['files'])
        assert source['original_six_calls_and_numerical_functions_unchanged']
        assert source['actual_numeric_or_stage_or_SSH_calls'] == 0
        assert not source['new_CPU_RAM_thread_affinity_GPU_limits']
        for pair in source['runtime_source_map']:
            assert ref(pair['template']['path']) == pair['template']
            assert ref(pair['candidate']['path']) == pair['candidate']
        grant = checked(source['human_series_authority'])
        assert source['same_once_slot'] in grant['slots']
        assert grant['approved'] and grant['actual_human_message'] == '该系列任务全部批准'
        assert not source['same_once_slot']['automatic_retry_after_new_failure']
        collection = checked(source['actual_final_storage_collection'])
        assert collection['all_schema_witness_key_order_and_original_witness_bytes_verified']
        assert collection['full_stored_and_decoded_SHA_reread_on_terminal_collection']
        ready = dict(
            at=datetime.datetime.now().astimezone().isoformat(), sequence=sid, seed=1337,
            events=source['events'], factor_rows=source['factor_rows'], stage_files=19,
            stage_bytes=manifest['total_bytes'], contract=ref(contract_path),
            manifest=ref(manifest_path),
            controller=ref(folder/f'control_first{sid}_once.py'),
            collector=ref(folder/f'collect_first{sid}_once.py'),
            runner=ref(folder/f'run_first{sid}_complete_cache_candidate.py'),
            preflight=ref(folder/f'preflight_first{sid}_complete_cache_candidate.py'),
            source_controls=ref(folder/'source-binding-offline-controls.json'),
            once_controls=ref(folder/'once-control-and-collection-offline-checks.json'),
            actual_storage_guards=ref(folder/'actual-storage-and-model-source-controls.json'),
            own_decoded_resource_admission=ref(folder/'actual-storage-and-model-source-controls.json'),
            source_preparation=pin, actual_storage_collection=source['actual_final_storage_collection'],
            human_series_authority=source['human_series_authority'], same_once_slot=source['same_once_slot'],
            same_once_slot_no_additional_authority=True, stage_or_execution_attempts=0,
            serial_predecessor=source['serial_predecessor'], all_earlier_serial_prefix_retained=True,
            original_six_numeric_oracles_and_factor_functions_unchanged=True,
            semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
            physical_file_identity_bytes=source['decoded_bytes'],
            storage_fidelity_only_currently=True, not_Linux_or_full_numeric_acceptance=True,
            new_CPU_RAM_thread_affinity_GPU_limits=False,
            requires_before_any_stage=[
                source['serial_predecessor']+' full numeric/source/model/factors and all earlier serial predecessors',
                'fresh112resources with this decoded/stage size and original8GiB reserve',
                'fresh remote unused-attempt check and exact source-bound alias of existing series grant',
                'original frozen source/model/environment preflight before one complete attempt',
            ],
            source_archive_rank=json.loads((folder/'source_terminal.json').read_bytes())['contract']['rank'],
            finalizer=ref(Path(__file__)), local_preparation_only=True,
            remote_unused_state_requires_fresh_prelaunch_check=True,
            new_numeric_run_started=False, new_source_transfer_started=False,
            new_numeric_acceptance=False, goal_complete=False,
        )
        assert ready['runner']['sha256'] == contract['runner']['sha256']
        assert ready['controller']['sha256'] == once['controller_SHA']
        assert ready['collector']['sha256'] == once['collector_SHA']
        out = folder/'complete-entry-and-collection-preparation.json'
        save(out, ready)
        prepared.append(ref(out))

    op_path = PLAN/'operating-plan-current.json'
    op = json.loads(op_path.read_bytes())
    assert op['scope_packages'] == list('ABCDEFGHIJK') and not op['goal_complete']
    teacher = op['current_snapshot']['teacher1337']
    assert teacher['full_sequences'] == 14 and teacher['remaining'] == 32
    queue = next(row for row in op['operating_queue'] if row['id'] == 'teacher1337_remaining36')
    old_index_pin = teacher['unused_complete_entry_current_index']
    old_index = checked(old_index_pin)
    old_rows = old_index['unused_full_entry_preparations']
    assert len({row['sequence'] for row in old_rows}) == len(old_rows) == 11
    rows = copy.deepcopy(old_rows)
    current0062_pin = teacher['sequence0062_complete_entry_preparation']
    current0062 = checked(current0062_pin)
    for row in rows:
        if row['sequence'] == '0062':
            row.update(complete_preparation=current0062_pin, stage_bytes=current0062['stage_bytes'])
        checked(row['complete_preparation'])
    for pin in prepared:
        ready = checked(pin)
        sid = ready['sequence']
        assert sid not in {row['sequence'] for row in rows}
        rows.append(dict(sequence=sid, complete_preparation=pin, events=ready['events'],
                         factor_rows=ready['factor_rows'], stage_bytes=ready['stage_bytes'],
                         decoded_identity_bytes=ready['physical_file_identity_bytes'],
                         physical_transport_cap_bytes=ready['physical_file_identity_bytes'],
                         prepared_only=True, attempts=0))
    for row in rows:
        folder = Path(row['complete_preparation']['path']).parent
        assert not (folder/'stage-local-once-request.json').exists()
        assert not (folder/'numeric-local-once-request.json').exists()
    new_index = copy.deepcopy(old_index)
    new_index.update(at=datetime.datetime.now().astimezone().isoformat(), previous_index=old_index_pin,
                     unused_full_entry_preparations=rows, prepared_count=len(rows),
                     unused_complete_entry_count=len(rows),
                     serial_tail=['0008','0093','0062','0005','0004'],
                     newly_prepared_sources=prepared,
                     index_scope='13 locally unused complete entries;0048 active excluded;0010 retry separate;fresh remote attempt checks required before staging',
                     previous_list_rows=11, previous_declared_count=old_index['prepared_count'],
                     previous_count_discrepancy_corrected_from_actual_rows=True,
                     local_once_request_markers_absent=True,
                     remote_unused_state_not_rechecked_by_local_preparation=True)
    new_index.pop('newly_prepared_source', None)
    new_index_path = HERE/'current-thirteen-unused-complete-entry-index.json'
    save(new_index_path, new_index)
    save(HERE/'operating-plan-before-selection.json', op)
    teacher['unused_complete_entry_current_index'] = ref(new_index_path)
    for pin in prepared:
        sid = checked(pin)['sequence']
        teacher[f'sequence{sid}_complete_entry_preparation'] = pin
        queue[f'sequence{sid}_preparation'] = pin
    queue['unused_complete_entry_current_index'] = ref(new_index_path)
    queue['new_serial_tail_after0062'] = ['0005','0004']
    op['evidence_refs']['teacher1337_new0005_0004_complete_entries'] = ref(new_index_path)
    op['at'] = datetime.datetime.now().astimezone().isoformat()
    op_path.write_text(json.dumps(op, ensure_ascii=False, indent=2)+'\n')
    step = dict(at=op['at'], kind='bounded_goal_step_evidence_v1', classification='progress',
                previous_goal_turn_classification='verified_wait_with_current_process_and_storage_stage_evidence',
                reason='Prepared original0005/0004 complete six-oracle and factor entries under existing series grant; actual source/modeled reference guards pass; corrected unused-index list count and selected current0062 source pin. No execution or acceptance inferred.',
                new_evidence=prepared+[ref(new_index_path)], current_live_evidence=[],
                new_numeric_acceptance=False, new_numeric_run_started=False,
                new_source_transfer_started=False, new_qualified_sequences=0, goal_complete=False)
    save(HERE/'bounded-step.json', step)
    print(json.dumps(dict(preparations=prepared, unused_entry_count=len(rows),
                          stage_or_numeric_execution=False, step=str(HERE/'bounded-step.json'))))


if __name__ == '__main__':
    main()
