"""Offline synthetic Docker lifecycle controls only; no experiment retry."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
REMOTE = '/home/lbin/rbf-guard-first-supervisor-controls-20261015'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'

HARNESS = r'''
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,threading,time
import guard_first_container_supervisor_candidate as supervisor
import exact_container_wall_guard as guard
r=Path(__file__).resolve().parent
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
job="""import json,sys,time,signal,pathlib,os
p=json.load(sys.stdin)
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert os.sched_getaffinity(0)=={2}
signal.signal(signal.SIGTERM,signal.SIG_IGN)
out=pathlib.Path('/output')
(out/'started.json').write_text(json.dumps(p))
time.sleep(p['sleep'])
(out/'done.json').write_text(json.dumps({'synthetic':True}))
"""
results=[]
for name,delay,wall,kill_client in [('natural',.2,5,False),('client-loss',2,6,True),('wall',30,2,False)]:
 root=r/name;root.mkdir();(root/'output').mkdir();(root/'job.py').write_text(job)
 resources={'CPU_affinity':[2],'RAM_bytes':2*1024**3,'swap_bytes':0,'wall_seconds':wall}
 raw=json.dumps({'resource_contract':resources},indent=2).encode();(root/'contract.json').write_bytes(raw)
 policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_name':r.name+'-'+name,
  'image':image,'CPU':2,'network':'none','job_root':str(root),'contract_name':'contract.json',
  'contract_sha256':hashlib.sha256(raw).hexdigest(),'resource_key':'resource_contract','wall_seconds':wall}
 cmd=['docker','run','--interactive','--pull=never','--name',policy['container_name'],
  '--user',str(os.getuid())+':'+str(os.getgid()),'--cpuset-cpus','2','--cpus','1',
  '--memory','2g','--memory-swap','2g','--pids-limit','64','--network','none','--read-only',
  '--cap-drop','ALL','--security-opt','no-new-privileges','--env','CUDA_VISIBLE_DEVICES=',
  '--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONDONTWRITEBYTECODE=1',
  '--mount','type=bind,src='+str(root)+',dst=/job,readonly',
  '--mount','type=bind,src='+str(root/'output')+',dst=/output',
  '--entrypoint','python3',image,'/job/job.py']
 observations=[];errors=[]
 def client_loss():
  try:
   until=time.monotonic()+15
   while not (root/'output/started.json').exists():
    assert time.monotonic()<until
    time.sleep(.02)
   admission=json.loads((root/'supervision/input-admission.json').read_bytes())
   pid=admission['client_PID'];cid=admission['container_id']
   args=Path('/proc/'+str(pid)+'/cmdline').read_bytes().split(b'\0')
   assert args[0].endswith(b'docker') and b'run' in args
   assert str(root/'supervision/owned-container-id').encode() in args
   os.kill(pid,signal.SIGKILL)
   current=guard.inspect(cid)
   assert current['State']['Running'] is True
   observations.append({'client_killed_after_input':True,'container_still_running':True})
  except BaseException as exc: errors.append(type(exc).__name__+':'+str(exc))
 thread=threading.Thread(target=client_loss) if kill_client else None
 if thread:thread.start()
 result=supervisor.supervise(root=root,command=cmd,policy_template=policy,
  request={'synthetic':True,'sleep':delay},guard_path=r/'exact_container_wall_guard.py',
  expected_guard_sha256=hashlib.sha256((r/'exact_container_wall_guard.py').read_bytes()).hexdigest())
 if thread:thread.join(16)
 assert not errors and (thread is None or not thread.is_alive()),errors
 state=result['final_state'];assert not state['Running'] and not state['OOMKilled']
 assert (root/'output/started.json').exists()
 admission=json.loads((root/'supervision/input-admission.json').read_bytes())
 assert admission['guard_ready_before_request'] is True
 if name=='wall':
  assert not (root/'output/done.json').exists()
  assert state['ExitCode']==137
 else:
  assert (root/'output/done.json').exists() and state['ExitCode']==0
  assert result['outcome']=='container_exited'
 if kill_client:assert len(observations)==1
 results.append({'name':name,'result':result,'observations':observations,
  'guard_before_input':True,'output_preserved':True,'resource_contract':resources})
value={'status':'completed','synthetic_lifecycle_controls':results,'real_inputs_mounted':False,
 'scientific_acceptance':False,'real_storage_retry_started':False}
(r/'result.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
'''

DEPLOY = r'''
import sys,json,base64,hashlib,os,subprocess,shutil
from pathlib import Path
p=json.load(sys.stdin);r=Path(p['root']);assert not r.exists()
assert shutil.disk_usage(r.parent).free>32*1024**3
mem=dict(x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines())
assert int(mem['MemAvailable'].split()[0])*1024>8*1024**3
for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
 d=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
 cpus=d['HostConfig']['CpusetCpus'];assert cpus
 occupied=set()
 for section in cpus.split(','):
  bounds=list(map(int,section.split('-')));occupied.update(range(bounds[0],bounds[-1]+1))
 assert 2 not in occupied,'preserve existing CPU2 task'
r.mkdir()
for name,spec in p['files'].items():
 assert '/' not in name
 raw=base64.b64decode(spec['data'],validate=True)
 assert hashlib.sha256(raw).hexdigest()==spec['sha256'];(r/name).write_bytes(raw)
with (r/'harness.log').open('x') as log:
 process=subprocess.Popen([sys.executable,'-u',str(r/'harness.py')],stdin=subprocess.DEVNULL,
  stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'root':str(r),'PID':process.pid,'real_inputs_mounted':False,'scientific_acceptance':False}))
'''


if __name__ == '__main__':
    out = HERE/'guard-first-supervisor-linux-launch-20261015.json'
    assert not out.exists(), 'preserve prior run'
    files = {name: (HERE/name).read_bytes() for name in (
        'guard_first_container_supervisor_candidate.py', 'exact_container_wall_guard.py')}
    files['harness.py'] = HARNESS.encode()
    compile(HARNESS, 'harness', 'exec')
    value = {'root': REMOTE, 'files': {name: {'data': base64.b64encode(raw).decode(),
        'sha256': hashlib.sha256(raw).hexdigest()} for name, raw in files.items()}}
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(DEPLOY)],
        input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record = {'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'real_inputs_mounted':False,'scientific_acceptance':False}
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
