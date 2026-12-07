"""Select a description-only unused candidate; never stage or run experiments."""
from pathlib import Path
import copy
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent


def ref(path):
    path = Path(path)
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
    proof = json.loads((HERE/'description-only-diff-proof.json').read_bytes())
    old = checked(proof['old_preparation'])
    contract = checked(proof['current_contract'])
    manifest = checked(proof['current_manifest'])
    assert proof['changed_contract_fields'] == ['scope', 'verification_source_chain.transport_proofs_scope']
    assert proof['all_other_contract_values_exactly_unchanged']
    assert proof['all19_candidate_files_full_SHA_verified']
    assert proof['source_stage_or_numeric_or_Task_calls'] == 0
    assert proof['actual_counts'] == dict(events=182, factor_rows=7119, witnesses=22854, typed_tables=214)
    pairs = proof['original_runtime_source_files_byte_equal']
    assert len(pairs) == 8
    for pair in pairs:
        assert ref(pair['old']['path']) == pair['old']
        assert ref(pair['current']['path']) == pair['current']
        assert Path(pair['old']['path']).read_bytes() == Path(pair['current']['path']).read_bytes()
    controls = json.loads((HERE/'source-binding-offline-controls.json').read_bytes())
    once = json.loads((HERE/'once-control-and-collection-offline-checks.json').read_bytes())
    storage = json.loads((HERE/'actual-storage-and-model-source-controls.json').read_bytes())
    assert controls['passed'] == 26 and once['passed'] == 28
    assert controls['candidate_contract_SHA'] == proof['current_contract']['sha256']
    assert once['manifest_SHA'] == proof['current_manifest']['sha256']
    assert storage['actual_runner_storage_assertions'] == 9 and len(storage['rejected']) == 6
    assert storage['all4_final_model_reference_files_full_SHA_read']
    assert storage['sequence0062_reference_rows'] == 7119
    assert len(manifest['files']) == 19 and manifest['total_bytes'] == 554274518
    assert sum(item['bytes'] for item in manifest['files']) == manifest['total_bytes']
    # Completed prior full-byte checks retain their actual timestamps. This
    # finalizer does not claim a second large-file read or remote admission.
    for key in ('human_series_authority', 'own_decoded_resource_admission', 'software_source_map_correction'):
        checked(old[key])
    ready = copy.deepcopy(old)
    ready['at'] = datetime.datetime.now().astimezone().isoformat()
    ready['stage_bytes'] = manifest['total_bytes']
    for key in ('contract', 'manifest', 'controller', 'collector', 'runner', 'preflight',
                'source_controls', 'once_controls', 'actual_storage_guards'):
        ready[key] = ref(HERE/Path(old[key]['path']).name)
    ready.update(
        superseded_preparation=proof['old_preparation'],
        description_only_diff_proof=ref(HERE/'description-only-diff-proof.json'),
        finalizer=ref(Path(__file__)),
        original8_runtime_files_byte_identical=True,
        local_preparation_only=True,
        remote_unused_state_requires_fresh_prelaunch_check=True,
        new_numeric_run_started=False,
        new_source_transfer_started=False,
        new_numeric_acceptance=False,
        goal_complete=False,
    )
    target = HERE/'complete-entry-and-collection-preparation.json'
    assert not target.exists()
    op_path = PLAN/'operating-plan-current.json'
    op = json.loads(op_path.read_bytes())
    t = op['current_snapshot']['teacher1337']
    assert t['sequence0062_complete_entry_preparation'] == proof['old_preparation']
    queue = [row for row in op['operating_queue'] if row.get('sequence0062_preparation') == proof['old_preparation']]
    assert len(queue) == 1
    save(HERE/'operating-plan-before-selection.json', op)
    save(target, ready)
    selected = ref(target)
    t.setdefault('unused0062_description_correction_history', []).append(proof['old_preparation'])
    t['sequence0062_complete_entry_preparation'] = selected
    queue[0]['sequence0062_prior_preparation_preserved'] = proof['old_preparation']
    queue[0]['sequence0062_preparation'] = selected
    op['evidence_refs']['teacher1337_unused0062_description_correction'] = ref(HERE/'description-only-diff-proof.json')
    op['evidence_refs']['teacher1337_unused0062_current_preparation'] = selected
    op_path.write_text(json.dumps(op, ensure_ascii=False, indent=2)+'\n')
    step = dict(
        at=ready['at'], kind='bounded_goal_step_evidence_v1', classification='progress',
        previous_goal_turn_classification='verified_wait_with_actual0048_and3090_counter_growth',
        reason='Corrected unused0062 stale description counts and selected its SHA-bound candidate; all8 runtime files remain byte-identical and original once slot, source, budget and tolerances remain unchanged.',
        new_evidence=[selected, ref(HERE/'description-only-diff-proof.json')],
        current_live_evidence=[], new_numeric_acceptance=False,
        new_numeric_run_started=False, new_source_transfer_started=False,
        new_qualified_sequences=0, goal_complete=False,
    )
    save(HERE/'bounded-step.json', step)
    print(json.dumps(dict(preparation=selected, step=str(HERE/'bounded-step.json'),
                          new_stage_or_numeric_execution=False)))


if __name__ == '__main__':
    main()
