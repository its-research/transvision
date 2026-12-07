"""Reviewable selected-page candidate. New human retry approval required."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import launch_real_virtual_storage_dependency_fixed_candidate_ssh112 as previous

HERE=previous.HERE
ROOT=previous.ROOT
original=previous.original
REMOTE='/home/lbin/rbf-teacher-rank2-0002-selected-pages-candidate-20261015'
CONTRACT=HERE/'real-virtual-storage-selected-pages-candidate-contract-20261015.json'
AUTHORIZATION=HERE/'real-virtual-storage-selected-pages-retry-authorization-20261015.json'
SOURCE_NAMES=('run_virtual_teacher_storage_selected_pages_candidate.py',
 'compact_verified_pages_release_hook_candidate.py','selective_sqlite_page_cache_candidate.py',
 'unbuffered_indexed_archive_candidate.py','indexed_archive_from_binding_candidate.py',
 'guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py')
TOOL_SOURCES=previous.TOOL_SOURCES+('tools/event_track_v2x/compact_teacher_database.py',
 'transvision/models/event_track_v2x/compact_witness_storage.py')
digest=previous.digest
canonical=previous.canonical


def programs():
    job,supervisor,deploy=previous.programs()
    anchor='from run_virtual_teacher_storage_unbuffered_candidate import qualify'
    assert job.count(anchor)==1
    job=job.replace(anchor,'from run_virtual_teacher_storage_selected_pages_candidate import qualify')
    anchor="assert shutil.disk_usage(root.parent).free>c['min_disk_free_reserve_bytes']"
    assert deploy.count(anchor)>=1
    extra="""last=contract['last_failed_storage_attempt'];lastroot=pathlib.Path(last['root'])
lastinfo=json.loads(subprocess.check_output(['docker','inspect',last['container_id']],text=True))[0]
assert lastinfo['Id']==last['container_id'] and not lastinfo['State']['Running'] and lastinfo['State']['ExitCode']==1
assert hashlib.sha256((lastroot/'supervision/supervisor-terminal.json').read_bytes()).hexdigest()==last['supervisor_terminal_sha256']
assert hashlib.sha256((lastroot/'supervision/guard/terminal.json').read_bytes()).hexdigest()==last['guard_terminal_sha256']
assert hashlib.sha256((lastroot/'output/job-terminal.json').read_bytes()).hexdigest()==last['job_terminal_sha256']
assert json.loads((lastroot/'supervision/guard/terminal.json').read_bytes())['action']=='stopped_at_original_wall'
assert [str(f.relative_to(lastroot/'output')) for f in (lastroot/'output').rglob('*') if f.is_file()]==['job-terminal.json']
"""
    deploy=deploy.replace(anchor,extra+anchor,1)
    for name,source in [('job',job),('supervisor',supervisor),('deploy',deploy)]:compile(source,name,'exec')
    return job,supervisor,deploy


def verify_contract(contract):
    old_raw=(HERE/'real-virtual-storage-dependency-fixed-candidate-contract-20261015.json').read_bytes()
    assert digest(old_raw)==contract['previous_candidate_contract_sha256']
    old=json.loads(old_raw)
    assert contract['resource_contract']==old['resource_contract']
    assert contract['source_page_cache_max_bytes']==1024**3
    assert contract['source_cache_released_before_any_compact_creation'] is True
    assert contract['source_integrity_cache_phase_max_file_bytes']==1024**3
    assert contract['compact_plus_rollback_journal_max_file_bytes']==2*old['resource_contract']['max_compact_bytes']
    assert contract['raw_plus_sealed_max_file_bytes']==old['resource_contract']['max_output_representations_bytes']
    assert contract['full_teacher_target_acceptance'] is contract['scientific_acceptance'] is False
    assert contract['existing_numeric_scratch_reservation_bytes']==old['existing_numeric_scratch_reservation_bytes']
    for key in ('task_id','archive_sha256','archive_bytes','member_name','binding_path','binding_file_sha256',
                'binding_canonical_sha256','expected_scan_source_pins','software_result_sha256','predecessor',
                'prior_real_attempt','prior_entry_failure'):
        assert contract[key]==old[key]
    expected={str((HERE/n).relative_to(ROOT)) for n in SOURCE_NAMES}|set(TOOL_SOURCES)
    assert set(contract['candidate_sources'])==expected
    for name,spec in contract['candidate_sources'].items():
        raw=(ROOT/name).read_bytes();assert len(raw)==spec['bytes'] and digest(raw)==spec['sha256']
    generated=dict(zip(('job','supervisor','deploy'),programs()))
    assert set(contract['program_sha256'])==set(generated)
    for name,pin in contract['program_sha256'].items():assert digest(generated[name].encode())==pin
    assert contract['program_sha256']['supervisor']==old['program_sha256']['supervisor']
    proof=contract['production_prefix_Linux_readback'];raw=(ROOT/proof['path']).read_bytes()
    assert digest(raw)==proof['sha256'];closure=json.loads(raw)
    assert closure['status']=='completed' and closure['tests']==14 and closure['failures']==closure['errors']==0
    assert closure['CPU_affinity']==[0] and closure['real_inputs_mounted'] is False
    assert closure['production_prefix_sha256']==digest(programs()[0].split('binding_raw=',1)[0].encode())
    for name,spec in contract['candidate_sources'].items():
        assert closure['source_pins'][name]==spec['sha256']
    proof=contract['selected_full_entry_Linux_readback'];raw=(ROOT/proof['path']).read_bytes()
    assert digest(raw)==proof['sha256'];result=json.loads(raw)
    assert result['status']=='completed' and result['tests']==14 and result['failures']==result['errors']==0
    assert result['RAM_bytes']==2*1024**3 and result['swap_bytes']==0 and result['network_disabled'] is True
    for name,pin in result['source_pins'].items():
        path=ROOT/name if name in contract['candidate_sources'] else HERE/name
        if name not in ('job.py','harness.py','qualification-contract.json'):
            assert path.is_file() and digest(path.read_bytes())==pin
    proof=contract['generated_supervisor_Linux_readback'];raw=(ROOT/proof['path']).read_bytes()
    assert digest(raw)==proof['sha256'];result=json.loads(raw)
    assert result['status']=='passed' and len(result['cases'])==2
    assert result['source_pins']['generated-supervisor.py']==contract['program_sha256']['supervisor']
    hook=(HERE/'compact_verified_pages_release_hook_candidate.py').read_text()
    hook=hook.replace('max_output_bytes,min_free_bytes=8*1024**3,progress=lambda report:None,\n                  before_destination_create=lambda:None):',
        'max_output_bytes,min_free_bytes=8*1024**3,progress=lambda report:None):').replace('        before_destination_create()\n','')
    assert hook==(HERE/'compact_verified_pages_candidate.py').read_text()
    failure=contract['last_failed_storage_attempt'];base=HERE/'dependency-fixed-storage-failure-readback-20261015'
    for name,key in [('supervision/supervisor-terminal.json','supervisor_terminal_sha256'),
                     ('supervision/guard/terminal.json','guard_terminal_sha256'),('output/job-terminal.json','job_terminal_sha256')]:
        assert digest((base/name).read_bytes())==failure[key]
    assert failure['root']==previous.REMOTE
    assert failure['container_id']=='e2d228ee2476fbc0992969e37c82de52afc47f2becd4ef7b63b88975622d357f'


def authorized_contract():
    if not __debug__:
        raise RuntimeError('entry requires normal Python')
    if not AUTHORIZATION.is_file():
        raise PermissionError('separate real storage retry approval is pending; no network accessed')
    authorization = json.loads(AUTHORIZATION.read_bytes())
    raw = CONTRACT.read_bytes()
    assert authorization['approved_retry'] is True and authorization['user_reply'].strip()
    assert authorization['contract_sha256'] == digest(raw)
    assert authorization['launcher_sha256'] == digest(Path(__file__).read_bytes())
    contract = json.loads(raw)
    verify_contract(contract)
    return contract, authorization


def main():
    contract, authorization = authorized_contract()
    from clearml import Task
    from clearml.backend_api.session import Session
    receipt = HERE/'real-virtual-storage-selected-pages-candidate-launch-20261015.json'
    assert not receipt.exists(), 'preserve prior attempt'
    binding = Path(contract['binding_path']).read_bytes()
    assert digest(binding) == contract['binding_file_sha256']
    assert digest(canonical(json.loads(binding))) == contract['binding_canonical_sha256']
    task = Task.get_task(task_id=contract['task_id'])
    coverage = json.loads((HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes())
    assert str(task.status) == 'completed'
    assert digest(task.data.script.diff.encode()) == coverage['producer_sha256']
    assert task.get_parameters()['General/recipe_sha256'] == coverage['recipe_sha256']
    artifact = task.artifacts['replay-rank2']
    assert (artifact.hash, artifact.size) == (contract['archive_sha256'], contract['archive_bytes'])
    job, supervisor, deploy = programs()
    files = {'job.py':job.encode(),'supervisor.py':supervisor.encode(),
        'binding.json':binding,'reviewed-candidate-contract.json':CONTRACT.read_bytes()}
    files.update({name:(ROOT/name).read_bytes() for name in contract['candidate_sources']})
    for name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
        files[name] = (HERE/name).read_bytes()
    pins = {name:digest(raw) for name,raw in files.items()}
    token = Session().token
    payload = {'root':REMOTE,'code_root':original.CODE_ROOT,'contract':contract,
        'contract_sha256':digest(CONTRACT.read_bytes()),
        'launcher_sha256':digest(Path(__file__).read_bytes()),
        'retry_authorization':authorization,'source_pins':pins,
        'guard_sha256':digest((HERE/'exact_container_wall_guard.py').read_bytes()),
        'request':{'url':artifact.url,'token':token,'source_pins':pins},
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':pins[name]} for name,raw in files.items()}}
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],
        input=json.dumps(payload),capture_output=True,text=True,timeout=30)
    record = {'returncode':run.returncode,'stdout':run.stdout.replace(token,'[REDACTED]'),
        'stderr':run.stderr.replace(token,'[REDACTED]'),'source_pins':pins,'remote_root':REMOTE,
        'contract_sha256':payload['contract_sha256'],'launcher_sha256':payload['launcher_sha256'],
        'scientific_acceptance':False,'full_teacher_target_acceptance':False}
    with receipt.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)


if __name__ == '__main__':
    main()
