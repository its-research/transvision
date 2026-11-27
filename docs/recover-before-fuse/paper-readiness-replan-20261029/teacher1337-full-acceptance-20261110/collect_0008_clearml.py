"""Independent Linux readback of original0008 ClearML results, once only.

Reads all registered output bytes, every archive member, the original stage
archive and the full original rank archive. Saves small evidence only. The
separate actual client terminal and external preservation still gate the join.
"""
from pathlib import Path
import datetime
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tarfile
from urllib.parse import urlsplit

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
OUT = ROOT/'0008-clearml-complete-readback-once'
MIRROR = Path('/home/lbin/rbf0094-index24-preparation-20261109/mirror')
P = MIRROR/'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029'
INDEX = MIRROR/'local-workspace/transvision/docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/original1337-ten-targets-ten-factors-current-source-join-20261028.json'
POST = ROOT/'postcheck_original_rank6_completed.py'
STAGE = Path('/home/lbin/rbf0008-A100-package-preparation-20261109/original19-once/sequence0008-original-payload.tar')
ORIGINAL_TASK = 'da292c8e4a084b689f8b1daedbc42cbd'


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
    preparation = json.loads((ROOT/'0008-collection-preparation.json').read_bytes())
    assert sha(__file__) == preparation['collector_SHA256']
    archive_reader = module('complete_archive_reader', ROOT/'verify_complete_artifact_archive.py',
                            preparation['archive_reader_SHA256'])
    adapter = module('truthful_ClearML_transport', ROOT/'clearml_collection_transport_adapter.py',
                     preparation['transport_adapter_SHA256'])
    source_reader = module('original_seven_stream', ROOT/'verify_registered_source_seven.py',
                          '4ab0cab30a0112ae488969925d515b39a2137d589545410c0c8aac6812847f7e')
    attempt = json.loads((ROOT/'0008-four-gpu-attempt-once.json').read_bytes())
    assert attempt['stage'] == 'submitted' and attempt['automatic_retry'] is False
    assert attempt['entry_SHA256'] == preparation['producer_entry_SHA256']
    task = Task.get_task(task_id=attempt['task_id'])
    task.reload()
    assert str(task.status) in ('completed', 'failed', 'stopped'), 'Wait for the same task'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest() == attempt['entry_SHA256']
    assert task.data.to_dict()['container'] == attempt['container']
    assert task.get_parameters()['General/plan_SHA256'] == attempt['plan_SHA256']
    assert json.loads(task.get_parameters()['General/plan']) == attempt['plan']
    session = Session()
    def snapshot(value):
        return dict(task_id=value.id, status=str(value.status), worker=value.data.to_dict().get('last_worker'),
                    artifacts={k:dict(bytes=v.size,sha256=v.hash,url=v.url) for k,v in value.artifacts.items()})
    before = snapshot(task)
    OUT.mkdir(exist_ok=False)
    save(OUT/'actual-Task-before.json', before)
    def response(artifact, host='10.100.34.118:8081'):
        url = urlsplit(artifact.url)
        assert url.scheme == 'http' and url.netloc == host and not url.username and not url.password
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
        with (OUT/(name+'.json')).open('xb') as stream:
            stream.write(raw)
        return json.loads(raw)
    execution = small('execution')
    assert execution['task_id'] == task.id and execution['worker'] == before['worker']
    assert execution['entry_SHA256'] == attempt['entry_SHA256']
    assert execution['plan_SHA256'] == attempt['plan_SHA256']
    if 'complete-output-manifest' in task.artifacts:
        manifest = small('complete-output-manifest')
        artifact = task.artifacts['complete-output']
        assert manifest['archive_bytes'] == artifact.size and manifest['archive_SHA256'] == artifact.hash
        assert manifest['all_outputs_preserved'] is True
        keep = {n for n,pin in manifest['members'].items() if pin['bytes'] < 2*1024**2}
        allowance = sum(manifest['members'][n]['bytes'] for n in keep)
        assert allowance < 64*1024**2 and shutil.disk_usage(ROOT).free > 8*1024**3+32*1024**2+allowance
        output = OUT/'readback/output'
        output.mkdir(parents=True)
        with response(artifact) as value:
            complete = archive_reader.verify(value.raw,artifact.size,artifact.hash,manifest['members'],
                                              keep=keep,destination=output)
        save(OUT/'complete-registered-output-readback.json',complete)
        assert sha(output/'execution.json') == task.artifacts['execution'].hash
    if before['status'] != 'completed' or execution['status'] != 'numerical_components_passed_pending_independent_complete_readback':
        save(OUT/'failed-Task-preservation.json',dict(task_id=task.id,Task_status=before['status'],
             final_sequence_accepted=False,automatic_retry=False,existing_artifacts_preserved=True))
        print(json.dumps(dict(task_id=task.id,failed_Task_evidence_preserved=True,accepted=False)))
        return
    assert set(task.artifacts) == {'execution','complete-output','complete-output-manifest'}
    assert execution['original_six_predicates_and_factor_tolerances_unchanged'] is True
    assert execution['numerical_execution_started'] is True and execution['automatic_retry'] is False
    for key in ('preflight','numeric'):
        record = execution[key]
        name = 'source-preflight' if key == 'preflight' else 'numeric'
        assert record['stage'] == name
        assert json.loads((output/(name+'-terminal.json')).read_bytes()) == record
        assert sha(output/(name+'.stdout.log')) == record['stdout_SHA256']
        assert sha(output/(name+'.stderr.log')) == record['stderr_SHA256']
        assert type(record['actual_child_exit_code']) is int and record['actual_child_exit_code'] == 0
        assert record['restrictions_parse_error'] is None
        assert record['restrictions']['uid'] == record['restrictions']['gid'] == 65534
        assert record['restrictions']['landlock_abi'] >= 3
        assert record['restrictions']['after']['NoNewPrivs'] == '1'
        assert all(int(record['restrictions']['after'][k],16) == 0 for k in ('CapInh','CapPrm','CapEff','CapAmb'))
    package = Task.get_task(task_id='c024d252b1924e17b77a04c8c9d1d2b8')
    package.reload()
    assert str(package.status) == 'completed'
    asset = package.artifacts['original0008-payload']
    assert asset.size == 578181120 and asset.hash == 'ef843977951f8b10ea8441b51186261a77ac99585b8acfb6ab3a788bfbf72e7e'
    assert STAGE.stat().st_size == asset.size
    with tarfile.open(STAGE,'r:') as archive:
        raw = archive.extractfile('candidate-stage-manifest.json').read()
    assert hashlib.sha256(raw).hexdigest() == '3d60a6ea32b8c5ec771fa080d8a6a5f2da53c10e2867a959e18e74bf9f3de685'
    stage = json.loads(raw)
    assert len(stage['files']) == 19 and stage['total_bytes'] == 578150347
    pins = {p['name']:dict(bytes=p['bytes'],sha256=p['sha256']) for p in stage['files']}
    pins['candidate-stage-manifest.json'] = dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    with STAGE.open('rb') as stream:
        stage_proof = archive_reader.verify(stream,asset.size,asset.hash,pins,
            keep={n for n,p in pins.items() if p['bytes']<2*1024**2},destination=OUT/'readback')
    save(OUT/'original-stage-complete-readback.json',stage_proof)
    source_path = ROOT/'original-source-and-capacity-inputs.json'
    assert sha(source_path) == 'fe11901ff4b568055763ff5b7cef2ef390bc9c98cde5eb981c1604daef8a0f36'
    source = json.loads(source_path.read_bytes())
    source_task = Task.get_task(task_id=source['original_source_Task'])
    source_task.reload()
    assert source_task.id == ORIGINAL_TASK and str(source_task.status) == 'completed'
    original = source_task.artifacts[source['archive_key']]
    assert original.size == source['archive_bytes'] and original.hash == source['archive_SHA256']
    with response(original) as value:
        source_proof = source_reader.verify(value.raw,original.size,original.hash,source['original_seven_files'])
    source_task.reload()
    assert str(source_task.status) == 'completed'
    assert source_task.artifacts[source['archive_key']].hash == original.hash
    assert source_task.artifacts[source['archive_key']].size == original.size
    assert source_proof == {k:execution['source7'][k] for k in source_proof}
    save(OUT/'original-seven-independent-readback.json',source_proof)
    task.reload()
    assert snapshot(task) == before, 'Task or artifact identity changed during readback'
    save(OUT/'actual-Task-after.json',snapshot(task))
    audit = module('original_report_audit',P/'audit_collected_teacher1337_receipt.py',adapter.ORIGINAL_SHA)
    adapter_proof = adapter.install(audit,P/'audit_collected_teacher1337_receipt.py')
    post = module('original_report_postconditions',POST,
                  '61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc')
    post.B = Path('/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253/namespace')
    assert sha(INDEX) == '34464ca10fed71e3b1042553511d978261aa8efc87491c6ffd96a27036936f59'
    row = next(r for r in json.loads(INDEX.read_bytes())['rows'] if r['sequence']=='0008')
    v = OUT/'readback/output/verification'
    c = json.loads((OUT/'readback/first0008-complete-cache-candidate-contract.json').read_bytes())
    report = json.loads((v/'sequence-numeric-result.json').read_bytes())
    terminal = json.loads((v/'terminal.json').read_bytes())
    storage = json.loads((v/'independent-storage.json').read_bytes())
    factor = json.loads((v/'original-factors.json').read_bytes())
    contract_sha = sha(OUT/'readback/first0008-complete-cache-candidate-contract.json')
    assert contract_sha == report['contract_sha256'] == terminal['contract_sha256'] == storage['contract_sha256'] == '1a02c2b942c6b722b0376fb2b0d1552691ae94c85434f655d4d4b80179fe8c46'
    assert sha(v/'sequence-numeric-result.json') == terminal['numeric_result_sha256']
    assert sha(v/'independent-storage.json') == terminal['independent_storage_sha256']
    n = report['numeric']
    proof = dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0008',seed=1337,
        transport_kind='ClearML_complete_registered_artifacts',legacy_SSH_transport_used=False,
        ClearML_task_id=task.id,ClearML_task_status=before['status'],ClearML_worker=before['worker'],
        ClearML_entry_SHA256=attempt['entry_SHA256'],actual_preflight_child_exit_code=0,actual_numeric_child_exit_code=0,
        complete_registered_readback_SHA256=sha(OUT/'complete-registered-output-readback.json'),
        stage_complete_readback_SHA256=sha(OUT/'original-stage-complete-readback.json'),
        source_stream_proof_SHA=sha(OUT/'original-seven-independent-readback.json'),
        source_location='current_registered_original_ClearML_archive',Mac_current_files_SHA_checked=False,
        independent_collection_completed_without_oracle_execution=True,
        actual_collection_client_terminal_checked_separately_before_join=True,
        all_small_outputs_and_source_SHA_read_back=True,source_gzip_full_SHA_reread_on112=True,
        registered_original_archive_size_SHA_refreshed=True,all7_original_source_members_current_SHA_reread=True,
        original_six_numeric_oracles_passed=True,source_preserved=True,
        semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],
        events=n['targets']['events'],factor_rows=n['causal']['observations'],observations=n['causal']['observations'],
        teacher_model_improvement_labels=n['targets']['labels'],original_factor_report=factor['factor_report'],
        postconditions=post.original_postconditions(n),contract_SHA=contract_sha,
        target_report=str(v/'sequence-numeric-result.json'),target_report_SHA=sha(v/'sequence-numeric-result.json'),
        transport_adapter=adapter_proof,full46_accepted=False,priority_training_admitted=False,
        Mac_SHA_or_numeric_computation=False,final_join_pending=True)
    audit.semantic_gates(proof,c,report,factor,storage,terminal,row,post)
    small_pins={p.relative_to(OUT/'readback').as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
                for p in (OUT/'readback').rglob('*') if p.is_file()}
    save(OUT/'all-small-files-SHA-readback.json',small_pins)
    save(OUT/'0008-ClearML-complete-source-target-factor-readback.json',proof)
    print(json.dumps(dict(task_id=task.id,sequence='0008',events=proof['events'],labels=proof['teacher_model_improvement_labels'],
         factors=proof['factor_rows'],original_six_semantic_gates_passed=True,
         entire_registered_output_and_source_archives_SHA_verified_on112=True,
         actual_collection_client_terminal_and_external_preservation_and_join_pending=True)))


if __name__ == '__main__':
    main()
