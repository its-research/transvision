"""Prepare two authorized, unused full-scope entries; no remote or numeric calls."""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json
import re
import shutil

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent
OLD = PLAN/'teacher1337-unused0062-metadata-description-correction-20261031'
INDEX = PLAN/'teacher1337-current17-collector-origin-reconciliation-20261031T134616/current17-plus0055-byte-qualified-index.json'
GRANT = PLAN/'teacher1337-series-direct-authorization-20261030T130246/direct-human-series-approval.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def checked(pin):
    assert ref(pin['path']) == pin
    return json.loads(Path(pin['path']).read_bytes())


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def function(text, name):
    return ast.dump(next(n for n in ast.parse(text).body
                        if isinstance(n, ast.FunctionDef) and n.name == name), include_attributes=False)


def six_calls(text):
    return [ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == 'verify_sequence']


def main():
    assert sha(INDEX) == '826b09fc94b2ac24d88624b90ccf982916686b23d823b11245fe0550b662f60c'
    # The literal authority pin is separately checked without inferred permission.
    assert sha(GRANT) == 'cff87e1d778160b0d48c5163e6513f819822adcaddcd06c2383dcda0dd48f415'
    grant = json.loads(GRANT.read_bytes())
    assert grant['approved'] and grant['actual_human_message'] == '该系列任务全部批准'
    assert grant['continue_other_source_ready_sequences_serially_after_prefix']
    index = json.loads(INDEX.read_bytes())
    prior_ready = json.loads((OLD/'complete-entry-and-collection-preparation.json').read_bytes())
    old_contract = checked(prior_ready['contract'])
    old_stage = checked(prior_ready['manifest'])
    old_runner = Path(prior_ready['runner']['path']).read_text()
    assert ref(prior_ready['runner']['path']) == prior_ready['runner']
    schedule_path = Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed1337/events.json')
    assert sha(schedule_path) == 'e007230ea83ac8bb4910cd6f819702b8171543c65f49b417d870d65d776f619e'
    schedule = json.loads(schedule_path.read_bytes())
    records = []
    for sid, predecessor in [('0005', '0062'), ('0004', '0005')]:
        dest = PLAN/f'teacher1337-sequence{sid}-complete-numeric-preparation-20261031'
        assert not dest.exists(), 'Existing prepared candidate must be inspected, never overwritten'
        row = next(r for r in index['rows'] if r['sequence'] == sid)
        prep = checked(row['source_preparation'])
        done = checked(row['original_final_collection'])
        assert done['all_schema_witness_key_order_and_original_witness_bytes_verified']
        assert done['full_stored_and_decoded_SHA_reread_on_terminal_collection']
        assert not done['new_numerical_acceptance']
        for original in row['files']:
            st = Path(original['file']['path']).stat()
            assert [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns] == original['current_identity']
        terminal = checked(prep['source_receipt'])
        batch = terminal['contract']
        events, factors = prep['events'], prep['expected_factor_rows_not_executed']
        witnesses, tables, decoded = done['witnesses'], done['nonwitness_typed_tables'], done['compact_bytes']
        slot = next(s for s in grant['slots'] if s['sequence'] == sid)
        assert (slot['events'], slot['factor_rows'], slot['execution_count']) == (events, factors, 1)
        assert not slot['automatic_retry_after_new_failure']
        assert batch['rank'] == {'0005': 4, '0004': 3}[sid]
        assert (events, factors, witnesses, tables, decoded) == {
            '0005': (204, 12287, 20113, 774, 2299301888),
            '0004': (201, 10797, 22509, 839, 2450714624),
        }[sid]
        dest.mkdir()
        contract = copy.deepcopy(old_contract)
        contract.update(kind=f'real_teacher_sequence{sid}_payload_cache_first_numeric_contract_v1',
                        sequence_id=sid, expected_events=events, expected_factor_rows=factors,
                        original_database=prep['database'], original_files=prep['original_files'],
                        artifact=batch['artifact_key'], archive_bytes=batch['registered_archive_bytes'],
                        archive_sha256=batch['registered_archive_sha256'])
        storage_dir = Path(row['source_preparation']['path']).parent
        for key, pin in old_contract['metadata'].items():
            src = OLD/pin['name']
            if key == 'source_preparation':
                src = storage_dir/'preparation.json'
            elif key == 'source_terminal':
                src = Path(prep['source_receipt']['path'])
            elif key == 'storage':
                src = storage_dir/f'attempt-once/sequence{sid}.compact.sqlite.storage.json'
            elif key == 'sealed':
                src = storage_dir/'attempt-once/sealed-compact-full-byte-readback.json'
            elif key == 'independent_storage':
                src = storage_dir/'attempt-once/independent-storage-readback.json'
            else:
                assert sha(src) == pin['sha256']
            dst = dest/pin['name']
            shutil.copyfile(src, dst)
            contract['metadata'][key] = dict(name=dst.name, bytes=dst.stat().st_size, sha256=sha(dst))

        def transform(text):
            pins = []
            def protect(match):
                pins.append(match.group())
                return f'__PIN_{len(pins)-1}__'
            text = re.sub(r'\b[0-9a-f]{64}\b', protect, text)
            text = text.replace('0062', sid).replace('rank7', f"rank{batch['rank']}").replace('rank-7/', f"rank-{batch['rank']}/")
            for before, after in [(182, events), (7119, factors), (22854, witnesses), (214, tables), (1706647552, decoded)]:
                text = re.sub(r'\b'+str(before)+r'\b', str(after), text)
            text = text.replace("batch['rank'] == 7", f"batch['rank'] == {batch['rank']}")
            text = text.replace("batch['all_original_file_members_to_verify'] == 35", f"batch['all_original_file_members_to_verify'] == {batch['all_original_file_members_to_verify']}")
            text = text.replace("batch['all_original_directory_members_to_verify'] == 6", f"batch['all_original_directory_members_to_verify'] == {batch['all_original_directory_members_to_verify']}")
            text = text.replace("batch['selected_member_count'] == 35", f"batch['selected_member_count'] == {batch['selected_member_count']}")
            for i, pin in enumerate(pins):
                text = text.replace(f'__PIN_{i}__', pin)
            return text

        names = ['batch_source_admission.py', 'run_first0062_complete_cache_candidate.py',
                 'preflight_first0062_complete_cache_candidate.py', 'control_first0062_once.py',
                 'collect_first0062_once.py', 'check_source_binding_controls.py',
                 'check_once_control_and_collection.py', 'check_actual_storage_and_model_source.py']
        source_map = []
        for name in names:
            dst = dest/name.replace('0062', sid)
            text = transform((OLD/name).read_text())
            compile(text, str(dst), 'exec')
            dst.write_text(text)
            source_map.append(dict(template=ref(OLD/name), candidate=ref(dst)))
        runner = dest/f'run_first{sid}_complete_cache_candidate.py'
        admission = dest/'batch_source_admission.py'
        contract['reader_sources']['batch_source_admission.py'] = dict(name=admission.name, bytes=admission.stat().st_size, sha256=sha(admission))
        contract['runner'] = dict(name=runner.name, bytes=runner.stat().st_size, sha256=sha(runner))
        contract['resources']['expected_decoded_scratch_bytes'] = decoded
        contract['resources']['scratch_identity_max_bytes'] = decoded
        contract['scope'] = f'Preparation only: original{sid} {events}events,{factors}factor rows,six frozen independent checks;semantic1e-8/factor1e-4,no staging or numerical execution.'
        chain = contract['verification_source_chain']
        chain.pop('complete0062_source_storage_proof_SHA')
        chain[f'complete{sid}_source_storage_proof_SHA'] = sha(dest/'independent_storage.json')
        chain['transport_proofs_scope'] = f'Prior0030Mac and0032Linux controls for unchanged reader;{sid} must independently reread all{witnesses} own witnesses and{tables} typed tables before numeric checks.'
        selected = [e for e in schedule['events'] if e['sequence_id'] == sid]
        assert len(selected) == events
        contract['factor_origin_us'] = schedule['origin_us_by_sequence'][sid]
        plan = next(x for x in prep['original_files'] if x['archive_member'].endswith('/plan.json'))
        assert sha(plan['path']) == plan['sha256']
        source_plan = json.loads(Path(plan['path']).read_bytes())
        assert hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest() == source_plan['events_sha256']
        cp = dest/f'first{sid}-complete-cache-candidate-contract.json'
        save(cp, contract)
        files = []
        for item in old_stage['files']:
            if item['name'].startswith('runtime/'):
                src = admission if item['name'].endswith('batch_source_admission.py') else Path(item['source'])
                files.append(dict(source=str(src), name=item['name'], bytes=src.stat().st_size, sha256=sha(src)))
        for src in [runner, cp, dest/f'preflight_first{sid}_complete_cache_candidate.py'] + [dest/v['name'] for v in contract['metadata'].values()]:
            files.append(dict(source=str(src), name=src.name, bytes=src.stat().st_size, sha256=sha(src)))
        gz = storage_dir/f'attempt-once/sequence{sid}.compact.sqlite.gz'
        assert sha(gz) == done['stored_SHA'] and gz.stat().st_size == done['stored_bytes']
        files.append(dict(source=str(gz), name='sample/sequence-0.compact.sqlite.gz', bytes=done['stored_bytes'], sha256=done['stored_SHA']))
        for name in ['plan.json', 'receipt.json']:
            item = next(x for x in prep['original_files'] if x['archive_member'].endswith('/'+name))
            assert sha(item['path']) == item['sha256']
            files.append(dict(source=item['path'], name='sample/'+name, bytes=item['bytes'], sha256=item['sha256']))
        assert len(files) == len({v['name'] for v in files}) == 19
        manifest = copy.deepcopy(old_stage)
        manifest.update(kind=f'teacher1337_{sid}_full_numeric_preparation_only_v1', sequence=sid,
                        total_bytes=sum(v['bytes'] for v in files), files=files,
                        expected_decoded_scratch_bytes=decoded,
                        storage_followup=row['original_final_collection'])
        save(dest/'candidate-stage-manifest.json', manifest)
        new_text = runner.read_text()
        assert six_calls(new_text) == six_calls(old_runner)
        restored = new_text.replace(sid, '0062').replace(str(factors), '7119')
        assert function(restored, 'independent_original_factors') == function(old_runner, 'independent_original_factors')
        for name in ['full_inputs', 'runtime_contract']:
            assert function(new_text, name) == function(old_runner, name)
        record = dict(at=datetime.datetime.now().astimezone().isoformat(), sequence=sid,
                      events=events, factor_rows=factors, witnesses=witnesses, typed_tables=tables,
                      decoded_bytes=decoded, stage_bytes=manifest['total_bytes'], stage_files=19,
                      source_template=ref(OLD/'complete-entry-and-collection-preparation.json'),
                      current_storage_index=ref(INDEX), actual_final_storage_collection=row['original_final_collection'],
                      current_original_file_stat_identity_matches_qualified_index=True,
                      original_large_files_prior_SHA_proof_reused_not_new_full_scan=True,
                      candidate19_files_full_SHA_verified=True, runtime_source_map=source_map,
                      serial_predecessor=predecessor, human_series_authority=ref(GRANT), same_once_slot=slot,
                      new_manifest=ref(dest/'candidate-stage-manifest.json'),
                      original_six_calls_and_numerical_functions_unchanged=True,
                      resource_file_boundary_uses_actual_decoded_bytes=True,
                      new_CPU_RAM_thread_affinity_GPU_limits=False,
                      actual_numeric_or_stage_or_SSH_calls=0, Task_created=False,
                      full_numeric_acceptance=False, goal_complete=False)
        save(dest/'source-preparation-only.json', record)
        records.append(ref(dest/'source-preparation-only.json'))
        print(json.dumps(dict(sequence=sid, stage_bytes=manifest['total_bytes'], events=events,
                              factors=factors, prepared_not_executed=True)), flush=True)
    save(HERE/'prepared-two-source-entries.json', dict(at=datetime.datetime.now().astimezone().isoformat(),
         source_entries=records, control_checks_still_required=True,
         actual_experiment_calls=0, goal_complete=False))


if __name__ == '__main__':
    main()
