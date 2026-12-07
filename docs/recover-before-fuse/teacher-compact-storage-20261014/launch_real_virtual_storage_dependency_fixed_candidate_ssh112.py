"""Reviewable candidate; separate human retry approval must precede network access."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import launch_real_virtual_storage_ssh112 as original

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REMOTE = '/home/lbin/rbf-teacher-rank2-0002-dependency-fixed-candidate-20261015'
CONTRACT = HERE/'real-virtual-storage-dependency-fixed-candidate-contract-20261015.json'
AUTHORIZATION = HERE/'real-virtual-storage-dependency-fixed-retry-authorization-20261015.json'
SOURCE_NAMES = (
    'run_virtual_teacher_storage_unbuffered_candidate.py',
    'unbuffered_indexed_archive_candidate.py',
    'indexed_archive_from_binding_candidate.py',
    'guard_first_container_supervisor_candidate.py',
    'exact_container_wall_guard.py')


TOOL_SOURCES = ('tools/event_track_v2x/compact_teacher_reader.py',
                'tools/event_track_v2x/verify_compact_teacher_collection.py')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def programs():
    job = original.JOB
    anchor = 'from run_virtual_teacher_storage_qualification import qualify'
    assert job.count(anchor) == 1
    job = job.replace(anchor,
        "sys.path.insert(0,str(root/'docs/recover-before-fuse/teacher-compact-storage-20261014'))\n"
        'from run_virtual_teacher_storage_unbuffered_candidate import qualify')
    old_supervisor, deploy = original.programs()
    node = next(n for n in ast.parse(old_supervisor).body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'cmd' for t in n.targets))
    command = ast.get_source_segment(old_supervisor, node.value)
    command = '[' + command[command.index("'docker'"):]
    supervisor = """import sys,json,pathlib,hashlib,resource
from guard_first_container_supervisor_candidate import supervise
p=json.load(sys.stdin);root=pathlib.Path(p['root']);c=p['resource_contract']
resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**3,8*1024**3))
""" + 'cmd=' + command + """
policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_name':root.name,
 'image':c['image'],'CPU':0,'network':'host','job_root':str(root),
 'contract_name':'qualification-contract.json','resource_key':'resource_contract',
 'contract_sha256':hashlib.sha256((root/'qualification-contract.json').read_bytes()).hexdigest(),
 'wall_seconds':c['wall_seconds']}
supervise(root=root,command=cmd,policy_template=policy,request=p['request'],
 guard_path=root/'exact_container_wall_guard.py',expected_guard_sha256=p['guard_sha256'])
"""
    pos = deploy.index('assert shutil.disk_usage(root.parent).free>')
    gate = """approval=p['retry_authorization']
assert approval['approved_retry'] is True and approval['user_reply'].strip()
assert approval['contract_sha256']==p['contract_sha256']
assert approval['launcher_sha256']==p['launcher_sha256']
reviewed=base64.b64decode(p['files']['reviewed-candidate-contract.json']['data'],validate=True)
assert hashlib.sha256(reviewed).hexdigest()==approval['contract_sha256']
assert json.loads(reviewed)==contract
failed=pathlib.Path(contract['prior_real_attempt']['root'])
assert not pathlib.Path('/proc/949213').exists(),'original failed supervisor remains live'
enforcement=(failed/'budget-enforcement.json').read_bytes()
assert hashlib.sha256(enforcement).hexdigest()==contract['prior_real_attempt']['budget_enforcement_sha256']
assert json.loads(enforcement)['after_state']['Running'] is False
assert json.loads((failed/'supervisor-terminal.json').read_bytes())['returncode']==-9
oldcid=contract['prior_real_attempt']['container_id']
oldinfo=json.loads(subprocess.check_output(['docker','inspect',oldcid],text=True))[0]
assert oldinfo['Id']==oldcid and oldinfo['State']['Running'] is False
entry=contract['prior_entry_failure'];entryroot=pathlib.Path(entry['root'])
assert not pathlib.Path('/proc/'+str(entry['PID'])).exists()
assert hashlib.sha256((entryroot/'supervision/supervisor-terminal.json').read_bytes()).hexdigest()==entry['supervisor_terminal_sha256']
assert hashlib.sha256((entryroot/'supervision/container.log').read_bytes()).hexdigest()==entry['log_raw_sha256']
entryinfo=json.loads(subprocess.check_output(['docker','inspect',entry['container_id']],text=True))[0]
assert entryinfo['Id']==entry['container_id'] and not entryinfo['State']['Running'] and entryinfo['State']['ExitCode']==1
assert not list((entryroot/'output').rglob('*'))

assert shutil.disk_usage(root.parent).free>c['min_disk_free_reserve_bytes']+2*c['max_compact_bytes']+c['other_reserved_bytes']+contract['existing_numeric_scratch_reservation_bytes']
"""
    deploy = deploy[:pos] + gate + deploy[pos:]
    anchor = " with (root/name).open('xb') as f:f.write(raw)"
    assert deploy.count(anchor) == 1
    deploy = deploy.replace(anchor, " (root/name).parent.mkdir(parents=True,exist_ok=True)\n" + anchor)
    anchor = "'code_root':p['code_root']}"
    assert deploy.count(anchor) == 1
    deploy = deploy.replace(anchor, "'code_root':p['code_root'],'guard_sha256':p['guard_sha256']}")
    for name, value in [('job', job), ('supervisor', supervisor), ('deploy', deploy)]:
        compile(value, name, 'exec')
    return job, supervisor, deploy


def verify_contract(contract):
    assert set(contract['candidate_sources']) == {str((HERE/name).relative_to(ROOT)) for name in SOURCE_NAMES} | set(TOOL_SOURCES)
    assert set(contract['program_sha256']) == {'job','supervisor','deploy'}
    assert sorted(p['kind'] for p in contract['software_readbacks']) == ['storage','supervisor']
    old_raw = (HERE/'real-virtual-storage-contract-20261015.json').read_bytes()
    assert digest(old_raw) == contract['original_contract_sha256']
    assert contract['resource_contract'] == json.loads(old_raw)['resource_contract']
    assert contract['existing_numeric_scratch_reservation_bytes'] == 2*1024**3
    for key in ('task_id','archive_sha256','archive_bytes','member_name','binding_file_sha256',
                'binding_canonical_sha256','expected_scan_source_pins','software_result_sha256','predecessor'):
        assert contract[key] == json.loads(old_raw)[key]
    for name, spec in contract['candidate_sources'].items():
        raw = (ROOT/name).read_bytes()
        assert len(raw) == spec['bytes'] and digest(raw) == spec['sha256']
    generated = dict(zip(('job','supervisor','deploy'), programs()))
    for name, expected in contract['program_sha256'].items():
        assert digest(generated[name].encode()) == expected
    for proof in contract['software_readbacks']:
        raw = (ROOT/proof['path']).read_bytes()
        assert digest(raw) == proof['sha256']
        result = json.loads(raw)
        if proof['kind'] == 'supervisor':
            assert result['status'] == 'passed' and len(result['cases']) == 3
            for source_name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
                assert result['source_pins'][source_name] == digest((HERE/source_name).read_bytes())
        else:
            assert result['status'] == 'completed' and result['Linux_full_storage_entry_controls'] == 3
            for source_name, source_digest in result['source_pins'].items():
                if source_name in contract['candidate_sources']:
                    assert source_digest == contract['candidate_sources'][source_name]['sha256']
    proof = contract['generated_supervisor_Linux_readback']
    raw = (ROOT/proof['path']).read_bytes()
    assert digest(raw) == proof['sha256']
    result = json.loads(raw)
    assert result['status'] == 'passed' and len(result['cases']) == 2
    assert result['source_pins']['generated-supervisor.py'] == contract['program_sha256']['supervisor']
    for source_name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):
        assert result['source_pins'][source_name] == digest((HERE/source_name).read_bytes())
    proof=contract['clean_dependency_closure_Linux_readback']
    raw=(ROOT/proof['path']).read_bytes();assert digest(raw)==proof['sha256']
    closure=json.loads(raw);assert closure['status']=='passed' and closure['full_storage_controls']==3
    assert closure['production_prefix_sha256']==digest(programs()[0].split('binding_raw=',1)[0].encode())
    for name in TOOL_SOURCES:
        assert closure['source_pins'][name]==contract['candidate_sources'][name]['sha256']
    failure = HERE/'real-virtual-storage-failure-readback-20261015/budget-enforcement.json'
    assert digest(failure.read_bytes()) == contract['prior_real_attempt']['budget_enforcement_sha256']
    assert contract['prior_real_attempt']['root'] == original.REMOTE
    assert contract['prior_real_attempt']['container_id'] == 'a7e70c96587a43ed72f03a9f5bd91164e70aea3f4d79fb4e52b69fddc21215a6'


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
    receipt = HERE/'real-virtual-storage-dependency-fixed-candidate-launch-20261015.json'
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
