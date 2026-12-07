"""Exact ETA candidate launch; default is offline check. No automatic retry."""
import base64,hashlib,json,shlex,subprocess,sys
from pathlib import Path
import launch_real_virtual_storage_clustered_sha_candidate_ssh112 as baseline
import eta_storage_contract_v2_candidate as contract_module
from eta_storage_programs_candidate import programs as eta_programs
HERE=baseline.HERE;ROOT=baseline.ROOT;original=baseline.original
CONTRACT=HERE/'eta-storage-reviewable-contract-v2-20261019.json'
AUTHORIZATION=HERE/'eta-storage-exact-retry-authorization-20261019.json'
REMOTE='/home/lbin/'+contract_module.ATTEMPT
digest=baseline.digest;canonical=baseline.canonical
ROOT_HELPERS=('conditional_container_supervisor_candidate.py','conditional_container_wall_guard_candidate.py',
 'eta_guard_observation_candidate.py','durable_eta_log_candidate.py','conditional_eta_extension_candidate.py',
 'storage_stage_eta_candidate.py')

LATEST_GUARD = r"""
eta_prior=contract['preserve_clustered_attempt'];eta_root=pathlib.Path(eta_prior['root'])
eta_info=json.loads(subprocess.check_output(['docker','inspect',eta_prior['container_id']],text=True))[0]
assert eta_info['Id']==eta_prior['container_id'] and not eta_info['State']['Running']
assert eta_info['State']['ExitCode']==eta_prior['exit_code'] and eta_info['State']['OOMKilled']==eta_prior['OOMKilled']
for name,pin in eta_prior['terminal_files'].items():
 assert hashlib.sha256((eta_root/name).read_bytes()).hexdigest()==pin
assert not any(f.is_symlink() for f in (eta_root/'output').rglob('*'))
assert {str(f.relative_to(eta_root/'output')):f.stat().st_size for f in (eta_root/'output').rglob('*') if f.is_file()}==eta_prior['preserved_output_file_sizes']
"""

def programs():
    job,supervisor=eta_programs();deploy=baseline.programs()[2]
    anchor="assert shutil.disk_usage(root.parent).free>c['min_disk_free_reserve_bytes']"
    deploy=deploy.replace(anchor,LATEST_GUARD+anchor,1)
    # Read-only preflight cannot reach mkdir, file delivery or process startup.
    a=deploy.index("approval=p['retry_authorization']")
    b=deploy.index("failed=pathlib.Path",a)
    approval=deploy[a:b]
    deploy=deploy[:a]+"if not p.get('read_only_preflight',False):\n"+''.join(' '+line for line in approval.splitlines(True))+deploy[b:]
    anchor="root.mkdir();(root/'output').mkdir()"
    deploy=deploy.replace(anchor,"if p.get('read_only_preflight',False):\n print(json.dumps({'status':'read_only_preflight_passed','remote_root':str(root),'free_bytes':shutil.disk_usage(root.parent).free,'MemAvailable_bytes':int(mem['MemAvailable'].split()[0])*1024,'scientific_acceptance':False}));sys.exit(0)\n"+anchor,1)
    compile(deploy,'eta_deploy','exec')
    return job,supervisor,deploy

def checked_contract():
    if not __debug__:raise RuntimeError('normal Python required')
    contract=json.loads(CONTRACT.read_bytes());contract_module.verify(contract)
    return contract

def authorized_contract():
    contract=checked_contract()
    if not AUTHORIZATION.is_file():raise PermissionError('exact new attempt approval not recorded; no network accessed')
    authorization=json.loads(AUTHORIZATION.read_bytes())
    if not (authorization.get('approved_retry') is True and authorization.get('user_reply','').strip()
        and authorization.get('contract_sha256')==digest(CONTRACT.read_bytes())
        and authorization.get('launcher_sha256')==digest(Path(__file__).read_bytes())):
        raise PermissionError('authorization does not bind this exact attempt')
    return contract,authorization

def preflight():
    contract=checked_contract()
    binding=Path(contract['binding_path']).read_bytes()
    assert digest(binding)==contract['binding_file_sha256']
    assert digest(canonical(json.loads(binding)))==contract['binding_canonical_sha256']
    payload={'root':REMOTE,'code_root':original.CODE_ROOT,'contract':contract,'read_only_preflight':True}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112',
        'python3 -u -c '+shlex.quote(programs()[2])],input=json.dumps(payload),capture_output=True,text=True,timeout=30)
    receipt={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'contract_sha256':digest(CONTRACT.read_bytes()),
             'launcher_sha256':digest(Path(__file__).read_bytes()),'deploy_sha256':digest(programs()[2].encode()),
             'remote_mutation':False,'scientific_acceptance':False}
    out=HERE/'eta-storage-readonly-preflight-20261019.json'
    with out.open('x') as stream:json.dump(receipt,stream,indent=2)
    print(json.dumps(receipt));raise SystemExit(run.returncode)

def main():
    contract, authorization = authorized_contract()
    receipt = HERE/'real-virtual-storage-eta-candidate-launch-20261019.json'
    assert not receipt.exists(), 'preserve prior attempt'
    from clearml import Task
    from clearml.backend_api.session import Session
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
    for name in ROOT_HELPERS:
        files[name] = (HERE/name).read_bytes()
    pins = {name:digest(raw) for name,raw in files.items()}
    token = Session().token
    payload = {'root':REMOTE,'code_root':original.CODE_ROOT,'contract':contract,
        'contract_sha256':digest(CONTRACT.read_bytes()),
        'launcher_sha256':digest(Path(__file__).read_bytes()),
        'retry_authorization':authorization,'source_pins':pins,
        'guard_sha256':digest((HERE/'conditional_container_wall_guard_candidate.py').read_bytes()),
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

if __name__=='__main__':
    if sys.argv[1:]==['--preflight']:preflight()
    elif sys.argv[1:]==['--execute']:main()
    elif not sys.argv[1:]:
        checked_contract();programs();print('Offline contract/program checks passed. No remote action.')
    else:raise SystemExit('Use no option, --preflight, or --execute')
