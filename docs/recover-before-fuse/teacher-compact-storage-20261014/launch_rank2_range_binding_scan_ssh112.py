"""Launch a disk-free registered rank2 binding scan after inventory completes.

No original database materialization, model reference export, numerical claim,
retry, deletion or GPU work. Credentials travel only through SSH/container stdin.
"""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE=Path(__file__).resolve().parent
REMOTE='/home/lbin/rbf-teacher-rank2-range-binding-20261015'

JOB=r'''
import sys,os,json,pathlib,hashlib,signal,resource,time,unittest,urllib.request
from urllib.parse import urlsplit
from range_sqlite_candidate import canonical,digest
from scan_range_archive_binding_candidate import scan
p=json.load(sys.stdin);root=pathlib.Path('/job');out=pathlib.Path('/output')
contract=json.loads((root/'scan-contract.json').read_bytes());c=contract['resource_contract']
signal.alarm(c['wall_seconds']);resource.setrlimit(resource.RLIMIT_FSIZE,(1024**2,1024**2))
cg=pathlib.Path('/sys/fs/cgroup')
assert os.sched_getaffinity(0)=={2}
assert (cg/'memory.max').read_text().strip()==str(c['RAM_bytes'])
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(pathlib.Path('/dev').glob('nvidia*'))
for name,sha in p['source_pins'].items():
 assert digest((root/name).read_bytes())==sha
inventory_raw=(root/'inventory.json').read_bytes()
assert digest(inventory_raw)==contract['inventory_file_sha256']
inventory=json.loads(inventory_raw)
assert digest(canonical(inventory))==contract['inventory_canonical_sha256']
assert (inventory['archive_bytes'],inventory['archive_sha256'])==(contract['archive_bytes'],contract['archive_sha256'])
assert p['task_id']==contract['task_id']
def progress(value):
 value.update(observed_at=time.time(),memory_current_bytes=int((cg/'memory.current').read_text()))
 print(json.dumps(value),flush=True)
try:
 suite=unittest.defaultTestLoader.loadTestsFromName('check_range_archive_binding_candidate.Controls')
 control=unittest.TextTestRunner(verbosity=1).run(suite)
 assert control.wasSuccessful() and control.testsRun==5
 origin=urlsplit(p['url'])
 assert origin.scheme=='http' and origin.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
 assert not (origin.username or origin.password or origin.query or origin.fragment)
 class NoRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,*args,**kwargs):return None
 request=urllib.request.Request(p['url'],headers={'Authorization':'Bearer '+p['token'],'Accept-Encoding':'identity'})
 progress({'stage':'full_original_archive_scan_begin','registered_bytes':inventory['archive_bytes']})
 with urllib.request.build_opener(NoRedirect).open(request,timeout=30) as stream:
  assert stream.status==200
  assert stream.headers.get('Content-Length')==str(inventory['archive_bytes'])
  assert stream.headers.get('Content-Encoding','identity')=='identity'
  result=scan(stream,inventory,inventory_sha256=contract['inventory_canonical_sha256'],
      block_bytes=c['max_compressed_block_bytes'],max_decoded_bytes=c['max_streamed_decoded_bytes'],
      max_members=1024,progress=progress)
 result.update(task_id=p['task_id'],artifact_name=contract['artifact_name'],
     source_pins=p['source_pins'],memory_peak_bytes=int((cg/'memory.peak').read_text()),
     CPU_affinity=[2],RAM_bytes=c['RAM_bytes'],swap_bytes=0,CUDA_disabled=True,status='completed')
 raw=json.dumps(result,indent=2).encode();assert len(raw)+4096<1024**2
 with (out/'range-binding.json').open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
 terminal={'status':'completed','result_sha256':digest(raw),'scientific_acceptance':False,'real_SQLite_read_qualified':False}
except BaseException as exc:
 terminal={'status':'failed','error_type':type(exc).__name__,
     'error':str(exc).replace(p['token'],'[REDACTED]'),'scientific_acceptance':False}
 with (out/'terminal.json').open('x') as f:json.dump(terminal,f)
 raise
else:
 with (out/'terminal.json').open('x') as f:json.dump(terminal,f);f.flush();os.fsync(f.fileno())
 progress({'stage':'full_original_archive_scan_completed','files':len(result['files'])})
'''

SUPERVISOR=r'''
import sys,json,pathlib,subprocess,datetime,resource
p=json.load(sys.stdin);root=pathlib.Path(p['root']);c=p['resource_contract']
resource.setrlimit(resource.RLIMIT_FSIZE,(1024**2,1024**2))
cmd=['timeout','--signal=TERM','--kill-after=10',str(c['wall_seconds']+10),'docker','run','--interactive',
 '--name',root.name,'--user',p['user'],'--cpuset-cpus','2','--cpus','1','--memory','2g','--memory-swap','2g',
 '--pids-limit','64','--network','host','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
 '--tmpfs','/tmp:rw,nosuid,nodev,size=16m','--env','CUDA_VISIBLE_DEVICES=',
 '--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
 '--volume',str(root)+':/job:ro','--volume',str(root/'output')+':/output:rw',
 '--entrypoint','python3',c['image'],'/job/job.py']
with (root/'progress.log').open('x') as log:
 run=subprocess.run(cmd,input=json.dumps(p['request']),text=True,stdout=log,stderr=subprocess.STDOUT)
result={'returncode':run.returncode,'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scientific_acceptance':False}
with (root/'supervisor-terminal.json').open('x') as f:json.dump(result,f)
'''

DEPLOY=r'''
import sys,json,pathlib,hashlib,base64,os,subprocess,shutil,datetime
p=json.load(sys.stdin);root=pathlib.Path(p['root']);contract=p['contract'];c=contract['resource_contract']
assert not root.exists() and not root.is_symlink(),'existing attempt must be inspected, never replaced'
assert 2 in os.sched_getaffinity(0),'CPU2 outside admitted host affinity'
prior=pathlib.Path(contract['predecessor']['remote_root'])
assert not pathlib.Path('/proc/'+str(contract['predecessor']['PID'])).exists(),'inventory predecessor still active'
assert json.loads((prior/'supervisor-terminal.json').read_bytes())['returncode']==0
inventory_raw=(prior/'output/inventory.json').read_bytes()
assert hashlib.sha256(inventory_raw).hexdigest()==contract['predecessor']['inventory_sha256']
inventory=json.loads(inventory_raw)
assert inventory['task_id']==contract['task_id'] and inventory['status']=='completed'
assert sorted(r['rank'] for r in inventory['ranks'])==[1,2,3,4,5,7]
assert shutil.disk_usage(root.parent).free>c['min_disk_free_reserve_bytes']+1024**2
mem=dict(line.split(':',1) for line in pathlib.Path('/proc/meminfo').read_text().splitlines())
assert int(mem['MemAvailable'].split()[0])*1024>c['min_MemAvailable_bytes']
# CPU2 must be absent from every managed running container's physical set.
ids=subprocess.run(['docker','ps','-q'],text=True,capture_output=True,check=True).stdout.split()
for cid in ids:
 item=json.loads(subprocess.run(['docker','inspect',cid],text=True,capture_output=True,check=True).stdout)[0]
 cpus=item['HostConfig']['CpusetCpus'];assert cpus,'unbounded active container CPU set'
 occupied=set()
 for section in cpus.split(','):
  ends=list(map(int,section.split('-')));occupied.update(range(ends[0],ends[-1]+1))
 assert 2 not in occupied,'CPU2 occupied by an existing container'
root.mkdir();(root/'output').mkdir()
for name,entry in p['files'].items():
 rel=pathlib.PurePosixPath(name);assert not rel.is_absolute() and '..' not in rel.parts
 raw=base64.b64decode(entry['data'],validate=True);assert hashlib.sha256(raw).hexdigest()==entry['sha256']
 with (root/name).open('xb') as f:f.write(raw)
with (root/'scan-contract.json').open('x') as f:json.dump(contract,f,indent=2)
admission={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'resource_contract':c,'free_bytes':shutil.disk_usage(root.parent).free,
 'MemAvailable_bytes':int(mem['MemAvailable'].split()[0])*1024,'source_pins':p['source_pins'],
 'inventory_predecessor_completed':True,'scientific_acceptance':False}
with (root/'admission.json').open('x') as f:json.dump(admission,f,indent=2)
request={'root':str(root),'user':str(os.getuid())+':'+str(os.getgid()),'resource_contract':c,'request':p['request']}
with (root/'supervisor.log').open('x') as log:
 process=subprocess.Popen(['python3','-u',str(root/'supervisor.py')],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 process.stdin.write(json.dumps(request).encode());process.stdin.close()
print(json.dumps({'PID':process.pid,'remote_root':str(root),'admission':admission}))
'''


def main():
    from clearml import Task
    from clearml.backend_api.session import Session
    out=HERE/'rank2-range-binding-launch-20261015.json'
    if out.exists():raise FileExistsError('prior launch preserved; inspect its exact handle')
    contract=json.loads((HERE/'real-rank2-range-binding-scan-contract-20261015.json').read_bytes())
    assert contract['deployment_ready'] is True,'prerequisite evidence not yet admitted'
    assert len(contract['predecessor']['inventory_sha256'])==64
    coverage=json.loads((HERE/'teacher1337-full-cohort-coverage-contract.json').read_bytes())
    task=Task.get_task(task_id=contract['task_id'])
    assert str(task.status)=='completed'
    assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==coverage['producer_sha256']
    assert task.get_parameters()['General/recipe_sha256']==coverage['recipe_sha256']
    artifact=task.artifacts[contract['artifact_name']]
    assert (artifact.hash,artifact.size)==(contract['archive_sha256'],contract['archive_bytes'])
    files={n:(HERE/n).read_bytes() for n in contract['source_sha256']}
    for name,sha in contract['source_sha256'].items():assert hashlib.sha256(files[name]).hexdigest()==sha
    inventory=Path(contract['inventory_path']).read_bytes()
    assert hashlib.sha256(inventory).hexdigest()==contract['inventory_file_sha256']
    files.update({'inventory.json':inventory,'job.py':JOB.encode(),'supervisor.py':SUPERVISOR.encode()})
    pins={n:hashlib.sha256(v).hexdigest() for n,v in files.items()}
    token=Session().token
    request={'task_id':task.id,'url':artifact.url,'token':token,'source_pins':pins}
    payload={'root':REMOTE,'contract':contract,'source_pins':pins,'request':request,
        'files':{n:{'sha256':pins[n],'data':base64.b64encode(v).decode()} for n,v in files.items()}}
    result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(DEPLOY)],
        input=json.dumps(payload),text=True,capture_output=True,timeout=30)
    record={'returncode':result.returncode,'stdout':result.stdout.replace(token,'[REDACTED]'),
        'stderr':result.stderr.replace(token,'[REDACTED]'),'source_pins':pins,
        'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'task_id':task.id,'remote_root':REMOTE,'scientific_acceptance':False,
        'persistent_archive_bytes':0,'database_materialization_permitted':False}
    # A prelaunch gate rejection has no live handle. Preserve it separately,
    # without preventing an authorized first launch once the predecessor ends.
    target=out if result.returncode==0 else HERE/'rank2-range-binding-prelaunch-observation-20261015.json'
    if target.exists():raise FileExistsError('prior observation preserved')
    target.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))
    if result.returncode:raise SystemExit(result.returncode)


if __name__=='__main__':main()
