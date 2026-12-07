"""Independent complete Linux readback of the new 0001 lossless-storage task.

This only qualifies storage fidelity. It never qualifies numerical teacher
targets, advances the sequence index, or interprets partial old Mac output.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from urllib.parse import urlsplit

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
OUT = ROOT / 'storage0001-clearml-complete-readback-once'
ENTRY_SHA = 'c075f35869ca469044fa3004fbe02465161494f4ac1a233db699843ce3e6bf4d'
PREP_SHA = 'd5956f754fdddee38fa09e6806e8ac388a791075dffd1b418a668ed7da0a80ab'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def module(name, path, expected):
    assert sha(path) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    os.environ['CLEARML_API_HOST'] = 'http://10.100.35.118:8008'
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    prep_path = ROOT / 'storage0001-frozen-inputs/original-preparation.json'
    assert sha(prep_path) == PREP_SHA
    original = json.loads(prep_path.read_bytes())
    prepared = json.loads((ROOT / 'storage0001-collection-preparation.json').read_bytes())
    assert prepared['collector_SHA256'] == sha(__file__)
    assert prepared['producer_entry_SHA256'] == ENTRY_SHA
    reader = module('frozen_complete_output_reader', ROOT / 'verify_complete_artifact_archive.py',
                    '3828a6db592fc913b71eb05106c654ea71a84960b078266447579b79e1e99c5b')
    source_reader = module('frozen_original_seven_reader', ROOT / 'verify_registered_source_seven.py',
                           '4ab0cab30a0112ae488969925d515b39a2137d589545410c0c8aac6812847f7e')
    attempt = json.loads((ROOT / 'storage0001-four-gpu-attempt-once.json').read_bytes())
    assert attempt['stage'] == 'submitted' and attempt['automatic_retry'] is False
    assert attempt['entry_SHA256'] == ENTRY_SHA
    task = Task.get_task(task_id=attempt['task_id'])
    task.reload()
    assert str(task.status) in ('completed', 'failed', 'stopped'), 'Wait for the same task'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == ENTRY_SHA
    assert task.data.to_dict()['container'] == attempt['container']
    assert task.get_parameters()['General/plan_SHA256'] == attempt['plan_SHA256']
    assert json.loads(task.get_parameters()['General/plan']) == attempt['plan']
    session = Session()
    def snapshot(value):
        return dict(task_id=value.id, status=str(value.status), worker=value.data.to_dict().get('last_worker'),
                    artifacts={k:dict(bytes=v.size,sha256=v.hash,url=v.url) for k,v in value.artifacts.items()})
    before = snapshot(task)
    assert before['worker'] in ('ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7')
    OUT.mkdir(exist_ok=False)
    save(OUT / 'actual-Task-before.json', before)
    def response(artifact):
        url = urlsplit(artifact.url)
        assert url.scheme == 'http' and url.netloc == '10.100.34.118:8081' and not url.username and not url.password
        value = requests.get(artifact.url, stream=True, allow_redirects=False, timeout=(15,180),
                             headers=session.add_auth_headers({'Accept-Encoding':'identity'}))
        assert value.status_code == 200 and value.headers.get('Content-Encoding','identity') == 'identity'
        value.raw.decode_content = False
        return value
    def small(name):
        artifact = task.artifacts[name]
        assert 0 < artifact.size < 2*1024**2
        with response(artifact) as value:
            raw = value.raw.read(artifact.size+1)
            assert len(raw) == artifact.size and value.raw.read(1) == b''
        assert hashlib.sha256(raw).hexdigest() == artifact.hash
        with (OUT / (name+'.json')).open('xb') as stream:
            stream.write(raw)
        return json.loads(raw)
    execution = small('execution')
    assert execution['task_id'] == task.id and execution['worker'] == before['worker']
    assert execution['entry_SHA256'] == ENTRY_SHA and execution['plan_SHA256'] == attempt['plan_SHA256']
    if 'complete-output-manifest' in task.artifacts:
        manifest = small('complete-output-manifest')
        artifact = task.artifacts['complete-output']
        assert manifest['archive_bytes'] == artifact.size and manifest['archive_SHA256'] == artifact.hash
        assert manifest['all_outputs_preserved'] is True
        keep = {n for n,pin in manifest['members'].items() if pin['bytes'] < 2*1024**2}
        allowance = sum(manifest['members'][n]['bytes'] for n in keep)
        assert allowance < 64*1024**2 and shutil.disk_usage(ROOT).free > 8*1024**3+32*1024**2+allowance
        output = OUT / 'readback'
        output.mkdir()
        with response(artifact) as value:
            complete_archive = reader.verify(value.raw, artifact.size, artifact.hash,
                                             manifest['members'], keep=keep, destination=output)
        save(OUT / 'complete-registered-output-readback.json', complete_archive)
        assert sha(output / 'execution.json') == task.artifacts['execution'].hash
    if before['status'] != 'completed' or execution['status'] != 'lossless_storage_passed_pending_independent_complete_readback':
        save(OUT / 'failed-Task-preservation.json', dict(task_id=task.id, Task_status=before['status'],
             storage_accepted=False, numerical_teacher_accepted=False, automatic_retry=False,
             existing_artifacts_preserved=True))
        print(json.dumps(dict(task_id=task.id, failed_Task_evidence_preserved=True, storage_accepted=False)))
        return
    assert set(task.artifacts) == {'execution', 'complete-output', 'complete-output-manifest'}
    assert execution['storage_execution_started'] is True and execution['numerical_oracle_execution'] is False
    assert execution['teacher_numeric_accepted'] is False and execution['all_source_files_preserved'] is True
    child = execution['storage_child']
    assert json.loads((output / 'storage-terminal.json').read_bytes()) == child
    assert type(child['actual_child_exit_code']) is int and child['actual_child_exit_code'] == 0
    assert sha(output / 'storage.stdout.log') == child['stdout_SHA256']
    assert sha(output / 'storage.stderr.log') == child['stderr_SHA256']
    assert child['restrictions_parse_error'] is None
    assert child['restrictions']['uid'] == child['restrictions']['gid'] == 65534
    assert child['restrictions']['landlock_abi'] >= 3
    assert child['restrictions']['after']['NoNewPrivs'] == '1'
    assert all(int(child['restrictions']['after'][k],16) == 0 for k in ('CapInh','CapPrm','CapEff','CapAmb'))
    v = output / 'attempt-once'
    complete = json.loads((v / 'source-bound-lossless-storage-complete.json').read_bytes())
    assert complete == execution['storage_result']
    assert complete['sequence'] == '0001' and complete['seed'] == 1337
    assert complete['source_task'] == original['source_task'] == 'da292c8e4a084b689f8b1daedbc42cbd'
    assert complete['original_database'] == original['database']
    for name in ['actual-exit.json', 'lossless-compaction-exit.json', 'independent-original-storage-readback-exit.json']:
        exit_record = json.loads((v / name).read_bytes())
        assert type(exit_record['exit_code']) is int and exit_record['exit_code'] == 0
    for key in ['storage_fidelity_only', 'all_original7_files_preserved_and_SHA_unchanged']:
        assert complete[key] is True
    for key in ['numeric_execution', 'scientific_acceptance', 'full_teacher_accepted', 'full_A_K_complete']:
        assert complete[key] is False
    independent = json.loads((v / 'independent-storage-readback.json').read_bytes())
    assert sha(v / 'independent-storage-readback.json') == complete['independent_storage_receipt_sha256']
    assert independent['all_original_witness_bytes_independently_equal'] is True
    assert independent['all_original_nonwitness_typed_tables_independently_equal'] is True
    assert independent['source_sha256'] == original['database']['sha256']
    assert independent['compact_sha256'] == complete['compact_sha256']
    assert independent['storage_receipt_sha256'] == sha(v / 'sequence0001.compact.sqlite.storage.json')
    assert independent['tables']['events']['rows'] == 183 and independent['tables']['observations']['rows'] == 5664
    sealed = json.loads((v / 'sealed-compact-full-byte-readback.json').read_bytes())
    assert sealed == complete['sealed'] and sealed['encoding'] == 'gzip'
    assert sealed['decoded_bytes'] == complete['compact_bytes'] and sealed['decoded_sha256'] == complete['compact_sha256']
    for name, size, pin in [('sequence0001.compact.sqlite',complete['compact_bytes'],complete['compact_sha256']),
                             ('sequence0001.compact.sqlite.gz',sealed['stored_bytes'],sealed['stored_sha256'])]:
        assert manifest['members']['attempt-once/'+name] == dict(bytes=size,sha256=pin)
    original_seven = json.loads((v / 'original7-source-full-SHA-readback.json').read_bytes())
    assert original_seven['files'] == original['original_files'] and original_seven['all7_SHA_equal'] is True
    source_task = Task.get_task(task_id=original['source_task'])
    source_task.reload()
    assert str(source_task.status) == 'completed'
    asset = source_task.artifacts['replay-rank1']
    assert asset.size == 52923689372 and asset.hash == '49916c0eaaa163b8ae93eb98bbee3bcecdebb5bc519b61de593ab9dd55f3ef2f'
    with response(asset) as value:
        source_proof = source_reader.verify(value.raw,asset.size,asset.hash,original['original_files'])
    source_task.reload()
    assert str(source_task.status) == 'completed'
    assert source_task.artifacts['replay-rank1'].hash == asset.hash and source_task.artifacts['replay-rank1'].size == asset.size
    current = json.loads((output / 'current-source.json').read_bytes())
    assert current == execution['source']
    assert all(current[key] == value for key,value in source_proof.items() if key != 'payload_saved')
    assert current['payload_saved'] is True
    assert current['all_selected_files_independently_reread_after_extraction'] is True
    assert current['registered_source_before_after_unchanged'] is True
    assert current['Mac_current_files_SHA_checked'] is False
    save(OUT / 'original-seven-independent-readback.json', source_proof)
    task.reload()
    assert snapshot(task) == before
    save(OUT / 'actual-Task-after.json', snapshot(task))
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(), sequence='0001', seed=1337,
        ClearML_task_id=task.id, ClearML_task_status=before['status'], ClearML_worker=before['worker'],
        ClearML_entry_SHA256=ENTRY_SHA, actual_storage_child_exit_code=0,
        complete_registered_readback_SHA256=sha(OUT / 'complete-registered-output-readback.json'),
        original_seven_independent_readback_SHA256=sha(OUT / 'original-seven-independent-readback.json'),
        storage_receipt_SHA256=sha(v / 'source-bound-lossless-storage-complete.json'),
        compact_bytes=complete['compact_bytes'], compact_SHA256=complete['compact_sha256'], sealed=sealed,
        full_original_archive_and_all_seven_source_members_SHA_passed=True,
        complete_output_archive_and_all_members_SHA_passed=True,
        original_storage_and_independent_byte_report_predicates_passed=True,
        original_sources_and_all_outputs_and_old_failed_attempt_preserved=True,
        source_location='current_registered_original_ClearML_archive', Mac_current_files_SHA_checked=False,
        storage_fidelity_only=True, numerical_teacher_accepted=False, formal_index_advanced=False,
        actual_client_terminal_and_external_preservation_still_required=True,
        Mac_SHA_or_numeric_computation=False, automatic_retry=False)
    save(OUT / 'storage0001-complete-source-storage-readback.json', proof)
    print(json.dumps(proof))


if __name__ == '__main__':
    main()
