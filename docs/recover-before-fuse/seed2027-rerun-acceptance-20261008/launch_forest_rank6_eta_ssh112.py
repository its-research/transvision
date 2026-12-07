"""One rank6 independent acceptance attempt. Offline package by default; no retry."""
import base64,hashlib,json,shlex,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
HELPERS=HERE.parent/'teacher-compact-storage-20261014'
ATTEMPT='rbf-forest2027-rank6-acceptance-20261019'
REMOTE='/home/lbin/'+ATTEMPT
BUNDLE=HERE/'rank6-eta-package-20261019'
SHA=lambda b:hashlib.sha256(b).hexdigest()
HARNESS=r'''
import json,sys,os,hashlib
from pathlib import Path
from shared_storage_supervisor_candidate import supervise
r=Path(__file__).resolve().parent;p=json.load(sys.stdin)
pins=json.loads((r/'source-pins.json').read_bytes())
for n,h in pins.items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h
q=json.loads((r/'qualification-contract.json').read_bytes());c=q['resource_contract'];image=q['image']
slot=Path('/home/lbin/rbf-shared-forest-teacher-storage-slot');slot.mkdir(exist_ok=True)
assert not slot.is_symlink() and slot.resolve()==slot
cmd=['docker','run','--interactive','--pull=never','--name',r.name,'--user',str(os.getuid())+':'+str(os.getgid()),
 '--cpuset-cpus',str(c['CPU_affinity'][0]),'--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
 '--network','host','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
 '--mount','type=bind,src='+str(r)+',dst=/job,readonly',
 '--mount','type=bind,src='+str(r/'output')+',dst=/output',
 '--mount','type=bind,src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle,dst=/Volumes/Data/test/recover-before-fuse,readonly',
 '--entrypoint','python3',image,'/job/job.py']
policy={'kind':'rbf_conditional_ETA_wall_guard_candidate_v1','container_name':r.name,'image':image,
 'CPU':c['CPU_affinity'][0],'network':'host','job_root':str(r),'contract_name':'qualification-contract.json',
 'contract_sha256':pins['qualification-contract.json'],'resource_key':'resource_contract','wall_seconds':c['wall_seconds'],'eta_extension':q['eta_extension']}
result=supervise(lease_slot=slot,admission_plan=q['shared_admission'],root=r,command=cmd,policy_template=policy,
 request=dict(p,source_pins=pins),guard_path=r/'conditional_container_wall_guard_candidate.py',
 expected_guard_sha256=pins['conditional_container_wall_guard_candidate.py'])
print(json.dumps(result))
'''
DEPLOY=r'''
import sys,json,base64,hashlib,os,subprocess
from pathlib import Path
p=json.load(sys.stdin);r=Path(p['root']);assert str(r)=='/home/lbin/rbf-forest2027-rank6-acceptance-20261019'
assert not r.exists();assert r.parent.resolve()==r.parent
# Check retained original namespace before writing an attempt directory.
base=Path('/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle')
assert base.is_dir() and base.resolve()==base
for f in p['input_manifest']['files']:
 path=base/f['bundle_relative_path'];assert path.is_file() and not path.is_symlink()
 assert path.stat().st_size==f['bytes']
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for b in iter(lambda:stream.read(1048576),b''):h.update(b)
 assert h.hexdigest()==f['sha256']
r.mkdir();(r/'output').mkdir()
for n,v in p['files'].items():
 assert '/' not in n and n not in ('.','..');raw=base64.b64decode(v['data'],validate=True)
 assert hashlib.sha256(raw).hexdigest()==v['sha256'];(r/n).write_bytes(raw)
with (r/'harness.log').open('xb') as log:
 child=subprocess.Popen(['python3','-u',str(r/'harness.py')],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 child.stdin.write(json.dumps(p['request']).encode());child.stdin.close()
print(json.dumps({'root':str(r),'supervisor_PID':child.pid,'input_bundle_SHA_readback':True,'scientific_acceptance':False}))
'''

def package():
    assert not BUNDLE.exists(),'preserve frozen package'
    contract=json.loads((HERE/'sequential-rank-execution-contract-v3-20261019.json').read_bytes())
    extension={'authority':'112可以超过四小时，只要eta日志齐全','attempt_id':ATTEMPT,'poll_seconds':30,'max_log_age_seconds':180,'max_log_bytes':67108864,'allow_unknown_eta':True}
    names=('forest_rank_inputs_candidate.py','bounded_rank_transport_progress_candidate.py','verify_original_forest_rank_progress_candidate.py','rank_durable_eta_observer_candidate.py','shared_storage_supervisor_candidate.py','shared_storage_lease_candidate.py')
    files={n:(HERE/n).read_bytes() for n in names}
    files['job.py']=(HERE/'original_forest_rank_job_eta_resource_candidate.py').read_bytes();files['harness.py']=HARNESS.encode();files['dispatch-binding.json']=(HERE/'dispatch-binding.json').read_bytes()
    files['stream_archive.py']=(HERE.parent/'teacher-storage-candidate-20261014/stream_archive.py').read_bytes()
    for n in ('conditional_container_supervisor_candidate.py','conditional_container_wall_guard_candidate.py','exact_container_wall_guard.py','eta_guard_observation_candidate.py','durable_eta_log_candidate.py','conditional_eta_extension_candidate.py','storage_stage_eta_candidate.py'):
        files[n]=(HELPERS/n).read_bytes()
    contract.update(eta_extension=extension,attempt_id=ATTEMPT,rank_to_execute=6,source_pins={n:SHA(b) for n,b in files.items()},launch_ready=False)
    files['execution-contract.json']=json.dumps(contract,indent=2).encode()
    q={'resource_contract':{'CPU_affinity':[0],'RAM_bytes':2147483648,'swap_bytes':0,'wall_seconds':14400},'eta_extension':extension,'image':'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','shared_admission':{'concurrent_storage_jobs':1,'scratch_bytes':17179869184,'free_floor_bytes':8589934592,'other_reserved_bytes':6442450944,'numeric_reserved_bytes':2147483648,'minimum_available_memory_bytes':8589934592}}
    files['qualification-contract.json']=json.dumps(q,indent=2).encode()
    pins={n:SHA(b) for n,b in files.items()};files['source-pins.json']=json.dumps(pins,indent=2).encode()
    for n,b in files.items():
        if n.endswith('.py'):compile(b,n,'exec')
    compile(DEPLOY,'deploy','exec')
    BUNDLE.mkdir()
    for n,b in files.items():(BUNDLE/n).write_bytes(b)
    print(json.dumps({'package':str(BUNDLE),'files':len(files),'remote_action':False}))

def execute():
    out=HERE/'rank6-eta-production-launch-20261019.json';assert not out.exists()
    # Pending teacher cannot be dispatched through its previous un-serialized launcher.
    assert not (HELPERS/'eta-storage-exact-retry-authorization-20261019.json').exists(),'reconcile teacher authorization and shared launcher first'
    prior=json.loads((HERE/'rank5-independent-readback-20261019/independent-summary.json').read_bytes())
    assert prior['rank_bytes_events_factors_verified'] is True and prior['scratch_absent'] is True
    assert prior['docker']['State']['ExitCode']==0 and not prior['docker']['State']['Running']
    pins=json.loads((BUNDLE/'source-pins.json').read_bytes())
    for n,h in pins.items():assert SHA((BUNDLE/n).read_bytes())==h
    from clearml import Task
    from clearml.backend_api.session import Session
    c=json.loads((BUNDLE/'execution-contract.json').read_bytes());t=Task.get_task(task_id=c['task_id'])
    old=Task.get_task(task_id='4e9019afec67453ba5a83e8401949991')
    assert str(t.status)=='completed' and t.get_parameters()==old.get_parameters()
    assert t.data.script.diff==old.data.script.diff and t.get_base_docker()==old.get_base_docker()
    assert t.get_parameters()['General/recipe_sha256']==c['recipe_sha256']
    a=t.artifacts['replay-rank6'];assert {'sha256':a.hash,'bytes':a.size}==c['ranks'][6]['artifact']
    files={n:{'data':base64.b64encode(f.read_bytes()).decode(),'sha256':SHA(f.read_bytes())} for f in BUNDLE.iterdir() if f.is_file() for n in [f.name]}
    token=Session().token
    payload={'root':REMOTE,'files':files,'input_manifest':json.loads((HERE/'original-input-bundle-manifest-20261019.json').read_bytes()),'request':{'rank':6,'url':a.url,'token':token}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -u -c '+shlex.quote(DEPLOY)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
    record={'returncode':run.returncode,'stdout':run.stdout.replace(token,'[REDACTED]'),'stderr':run.stderr.replace(token,'[REDACTED]'),'source_pins':pins,'remote_root':REMOTE,'task_id':t.id,'rank':6,'scientific_acceptance':False}
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record));raise SystemExit(run.returncode)
if __name__=='__main__':
    if sys.argv[1:]==['--execute']:execute()
    elif not sys.argv[1:]:package()
    else:raise SystemExit('default offline package; --execute single attempt')
