"""Read-only handoff check. No SSH, execution, grant creation or resource admission."""
from pathlib import Path
import argparse
import datetime
import hashlib
import importlib.util
import json
import sys

HERE = Path(__file__).resolve().parent
SOURCE = 'da292c8e4a084b689f8b1daedbc42cbd'
CID = '961b003474345964da4538b66b2451ace9db4e32b5edbc3fa240c6637507bb83'
START = '2026-10-31T08:04:43.173268483Z'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


def require(value, message):
    if not value:
        raise ValueError(message)


def read_pin(pin):
    path = Path(pin['path'])
    require(path.is_file() and not any(x.is_symlink() for x in (path, *path.parents)), 'ordinary pinned file required')
    raw = path.read_bytes()
    require(len(raw) == pin['bytes'] and hashlib.sha256(raw).hexdigest() == pin['sha256'], 'source SHA mismatch: ' + str(path))
    return raw


def verify_authority(series, index, preparation, manifest):
    require(series['approved'] is True and series['direct_human_message_received'] is True, 'human series approval missing')
    require(series['actual_human_message'] == '该系列任务全部批准' and series['source_task'] == SOURCE, 'wrong grant source')
    require(series['already_approved_serial_prefix'] == ['0055', '0029', '0080', '0057', '0048', '0016'], 'serial prefix changed')
    for key in ('continue_other_source_ready_sequences_serially_after_prefix',
                'keep_existing_predecessor_terminal_and_preservation_conditions',
                'actual_readiness_resource_and_full_source_contracts_required_before_each_attempt',
                'per_sequence_original_wall_and_work_budgets_preserved', 'current_sources_and_models_only',
                'no_new_CPU_RAM_thread_affinity_or_GPU_limits', 'no_GPU_disable', 'new_failure_no_automatic_retry'):
        require(series[key] is True, 'required series condition missing: ' + key)
    require(series['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and series['factor_ATOL_RTOL'] == [1e-4, 1e-4], 'grant tolerance changed')
    slots = [x for x in series['slots'] if x['sequence'] == '0025']
    require(len(slots) == 1, 'one exact slot required')
    slot = slots[0]
    require((slot['seed'], slot['source_task'], slot['events'], slot['factor_rows']) == (1337, SOURCE, 172, 3936), 'wrong slot scope')
    require(slot['attempt_slot'] == 'teacher1337/0025/current-planned-complete-independent-attempt', 'wrong once slot')
    for key in ('max_next_attempt_count', 'source_staging_count', 'source_preflight_count', 'execution_count'):
        require(type(slot[key]) is int and slot[key] == 1, 'once count changed')
    require(slot['already_running_do_not_duplicate'] is False and slot['automatic_retry_after_new_failure'] is False, 'slot not unused or permits retry')
    require(index['source_task'] == SOURCE and index['full_scoped_qualified_sequences'] == 15, 'wrong preceding accepted index')
    require(set(series['already_approved_serial_prefix'][:-1]) <= set(index['full_scoped_qualified_sequence_ids']), 'earlier mandatory predecessor missing')
    require('0025' not in index['full_scoped_qualified_sequence_ids'], 'do not repeat qualified sequence')
    require((preparation['sequence'], preparation['seed'], preparation['events'], preparation['factor_rows']) == ('0025', 1337, 172, 3936), 'wrong next preparation')
    require(preparation['same_once_slot_no_additional_authority'] and preparation['original_six_numeric_oracles_and_factor_functions_unchanged'], 'original scope changed')
    require(manifest['sequence'] == '0025' and manifest['seed'] == 1337 and len(manifest['files']) == 19, 'wrong stage manifest')
    require(manifest['total_bytes'] == preparation['stage_bytes'] == 484630394, 'stage size changed')
    require(manifest['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and manifest['factor_ATOL_RTOL'] == [1e-4, 1e-4], 'manifest tolerances changed')
    require(manifest['six_oracle_call_AST_unchanged'] and manifest['factor_function_AST_unchanged_after_sequence_and_count_substitution'], 'numerical source changed')


def verify_predecessor(proof, observation, report, factor, contract_sha):
    require(observation['container_identity']['Id'] == CID and observation['container_identity']['Image'] == IMAGE, 'wrong predecessor container')
    state = observation['state']
    require(state['StartedAt'] == START and state['Status'] == 'exited' and state['Running'] is False and state['ExitCode'] == 0, 'predecessor not successful terminal')
    require((proof['sequence'], proof['seed'], proof['events'], proof['factor_rows']) == ('0016', 1337, 143, 3469), 'wrong predecessor proof')
    require(proof['actual_container_exit_code'] == proof['actual_SSH_exit_code'] == 0, 'collection failed')
    require(proof['contract_SHA'] == report['contract_sha256'] == contract_sha, 'predecessor contract mismatch')
    for key in ('all_small_outputs_and_source_SHA_read_back', 'source_gzip_full_SHA_reread_on112',
                'registered_original_archive_size_SHA_refreshed', 'all7_original_source_members_current_SHA_reread',
                'original_six_numeric_oracles_passed', 'source_preserved'):
        require(proof[key] is True, 'incomplete predecessor: ' + key)
    require(proof['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and proof['factor_ATOL_RTOL'] == [1e-4, 1e-4], 'predecessor tolerance changed')
    require(report['unchanged_six_oracles_complete'] is True and report['sequence_id'] == '0016' and report['seed'] == 1337 and report['task_id'] == SOURCE, 'wrong numerical report')
    require(report['numeric']['targets']['events'] == 143 and report['numeric']['causal']['observations'] == 3469, 'incomplete numerical coverage')
    require(factor['sequence'] == '0016' and factor['original_database_SHA'] == report['original_database_sha256'], 'factor source mismatch')
    require(factor['factor_report'] == proof['original_factor_report'], 'factor report mismatch')
    require(factor['factor_report']['rows'] == 3469 and factor['factor_report']['atol'] == factor['factor_report']['rtol'] == 1e-4, 'incomplete original factor coverage')


def main():
    require(not sys.flags.optimize, 'original postcondition assertions must remain enabled')
    ap = argparse.ArgumentParser()
    ap.add_argument('--collection', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    ready = json.loads((HERE / 'readiness.json').read_bytes())
    require(read_pin(ready['entry']) == Path(__file__).read_bytes(), 'entry changed')
    pins = {k: json.loads(read_pin(v)) for k, v in ready['inputs'].items() if k != 'postconditions'}
    current = pins['next_preparation']
    for key in ('contract', 'manifest', 'controller', 'collector', 'runner', 'preflight', 'once_controls', 'collector_source_identity_correction'):
        read_pin(current[key])
    manifest = json.loads(read_pin(current['manifest']))
    verify_authority(pins['series'], pins['accepted_prefix_index'], current, manifest)
    # Inspect every linked older alias: a consumed once slot cannot be reset by moving files.
    alias = current
    seen = set()
    while True:
        controller = Path(alias['controller']['path'])
        require(str(controller) not in seen, 'cyclic candidate ancestry')
        seen.add(str(controller))
        require(not list(controller.parent.glob('*-local-once-request.json')), 'next once alias already consumed')
        if 'prior_preparation' not in alias:
            break
        alias = json.loads(read_pin(alias['prior_preparation']))
    result = dict(at=datetime.datetime.now().astimezone().isoformat(),
                  state='waiting_for_complete0016_collection', next_sequence='0025',
                  next_current_preparation=ready['inputs']['next_preparation'], same_existing_once_slot=True,
                  predecessor_verified=False, fresh112_resources_and_remote_unused_root_still_required=True,
                  original_stage_full_SHA_and_model_preflight_still_required=True,
                  stage_or_numeric_dispatch_permitted_by_this_record=False,
                  source_or_task_mutations=0, new_numeric_execution=False, new_acceptance=False)
    collection = args.collection.absolute()
    proof_path = collection / 'first0016-complete-source-target-factor-readback.json'
    if proof_path.exists():
        raw = json.loads((collection / 'SSH-observation.json').read_bytes())
        require(raw['actual_SSH_exit_code'] == 0, 'original collection SSH failed')
        observation = json.loads(raw['stdout'])
        files = json.loads((collection / 'all-small-files-SHA-readback.json').read_bytes())
        require(set(files) == set(observation['files']), 'incomplete small artifact index')
        for name, pin in files.items():
            rel = Path(name)
            require(not rel.is_absolute() and '..' not in rel.parts, 'unsafe artifact name')
            require(pin == {k: observation['files'][name][k] for k in ('bytes', 'sha256')}, 'SSH and local artifact identity differ')
            read_pin(dict(path=str(collection / 'readback' / rel), **pin))
        require((collection / 'readback/first0016-complete-cache-candidate-contract.json').read_bytes()
                == read_pin(ready['inputs']['predecessor_contract']), 'collected predecessor contract differs')
        proof = json.loads(proof_path.read_bytes())
        target = collection / 'readback/output/verification/sequence-numeric-result.json'
        require(Path(proof['target_report']).absolute() == target, 'report outside exact predecessor collection')
        require(hashlib.sha256(target.read_bytes()).hexdigest() == proof['target_report_SHA'], 'target report mismatch')
        report = json.loads(target.read_bytes())
        factor = json.loads((target.parent / 'original-factors.json').read_bytes())
        terminal = json.loads((target.parent / 'terminal.json').read_bytes())
        require(terminal['status'] == 'completed' and terminal['sequence_numeric_passed'] is True
                and terminal['verified_scratch_released'] is True, 'original terminal incomplete')
        require(terminal['numeric_result_sha256'] == proof['target_report_SHA']
                and terminal['contract_sha256'] == proof['contract_SHA'], 'terminal source mismatch')
        verify_predecessor(proof, observation, report, factor, ready['inputs']['predecessor_contract']['sha256'])
        original = ready['inputs']['postconditions']
        read_pin(original)
        spec = importlib.util.spec_from_file_location('original_full_teacher_postconditions', original['path'])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result['original_postconditions'] = module.original_postconditions(report['numeric'])
        require(result['original_postconditions'] == proof['postconditions'], 'original postconditions differ from collected proof')
        result.update(state='complete0016_passed_current0025_bound_fresh_resources_required', predecessor_verified=True)
    out = args.output.absolute()
    require(out.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not any(x.is_symlink() for x in (out, *out.parents)), 'external ordinary output required')
    with out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
