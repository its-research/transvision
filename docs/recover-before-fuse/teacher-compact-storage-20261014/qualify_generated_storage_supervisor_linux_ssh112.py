"""Qualify exact generated supervisor with tiny synthetic jobs, never real data."""
import base64
import hashlib
import json
import shlex
import subprocess

import launch_real_virtual_storage_guarded_unbuffered_candidate_ssh112 as candidate
import qualify_guard_first_supervisor_linux_ssh112 as lifecycle

HARNESS = r'''
from pathlib import Path
import hashlib,json,os,subprocess,time
r=Path(__file__).resolve().parent
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
job="""import json,sys,time,signal,pathlib,os
p=json.load(sys.stdin);cg=pathlib.Path('/sys/fs/cgroup')
assert os.sched_getaffinity(0)=={0}
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(pathlib.Path('/dev').glob('nvidia*'))
signal.signal(signal.SIGTERM,signal.SIG_IGN)
out=pathlib.Path('/output');(out/'started.json').write_text(json.dumps({'synthetic':True}))
time.sleep(p['sleep'])
(out/'completed.json').write_text(json.dumps({'synthetic':True}))
"""
cases=[]
for name,delay,wall in [('natural',.1,5),('timeout',30,2)]:
 root=r/name;root.mkdir();(root/'output').mkdir();(root/'code').mkdir()
 (root/'job.py').write_text(job)
 resources={'CPU_affinity':[0],'CPU_quota':1,'RAM_bytes':2*1024**3,'swap_bytes':0,
  'wall_seconds':wall,'image':image,'CUDA_disabled':True}
 (root/'qualification-contract.json').write_text(json.dumps({'resource_contract':resources}))
 p={'root':str(root),'code_root':str(root/'code'),'user':str(os.getuid())+':'+str(os.getgid()),
  'resource_contract':resources,'request':{'sleep':delay},
  'guard_sha256':hashlib.sha256((r/'exact_container_wall_guard.py').read_bytes()).hexdigest()}
 run=subprocess.run(['python3','-u',str(r/'generated-supervisor.py')],
  input=json.dumps(p),capture_output=True,text=True,timeout=20)
 (root/'supervisor-stdout.log').write_text(run.stdout);(root/'supervisor-stderr.log').write_text(run.stderr)
 assert run.returncode==0,run.stderr
 terminal=json.loads((root/'supervision/supervisor-terminal.json').read_bytes())
 admission=json.loads((root/'supervision/input-admission.json').read_bytes())
 state=terminal['final_state'];assert not state['Running'] and not state['OOMKilled']
 assert admission['guard_ready_before_request'] is True and terminal['request_started'] is True
 assert (root/'output/started.json').is_file()
 if name=='timeout':
  assert state['ExitCode']==137 and not (root/'output/completed.json').exists()
 else:
  assert state['ExitCode']==0 and (root/'output/completed.json').is_file()
 cases.append({'name':name,'terminal':terminal,'admission':admission,
  'output_preserved':True,'resource_contract':resources,'supervisor_returncode':run.returncode})
result={'status':'completed','scope':'exact generated supervisor, tiny synthetic job only',
 'cases':cases,'source_pins':{name:hashlib.sha256((r/name).read_bytes()).hexdigest() for name in
 ('generated-supervisor.py','guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py')},
 'real_inputs_mounted':False,'real_storage_retry_started':False,'scientific_acceptance':False}
(r/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''

if __name__ == '__main__':
    candidate.verify_contract(json.loads(candidate.CONTRACT.read_bytes()))
    out = candidate.HERE/'generated-storage-supervisor-linux-launch-20261015.json'
    assert not out.exists(), 'preserve prior controls'
    files = {name:(candidate.HERE/name).read_bytes() for name in (
        'guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py')}
    files['generated-supervisor.py'] = candidate.programs()[1].encode()
    files['harness.py'] = HARNESS.encode()
    compile(HARNESS,'synthetic_generated_supervisor_harness','exec')
    deploy = lifecycle.DEPLOY.replace('assert 2 not in occupied', 'assert 0 not in occupied').replace('CPU2 task','CPU0 task')
    value = {'root':'/home/lbin/rbf-generated-storage-supervisor-controls-20261015',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],
        input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record = {'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'real_inputs_mounted':False,'scientific_acceptance':False}
    with out.open('x') as stream:json.dump(record,stream,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
