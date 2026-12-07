"""Prepare control, then explicitly launch the first three compact factor checks."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import subprocess

P=Path(__file__).resolve().parent
PREP=P/'original-three-compact-factor-first-preparation-20261028'
ROOT='/home/lbin/rbf-original1337-three-compact-factor-first-20261028'

REMOTE=r'''
from pathlib import Path
import hashlib,json,sys,subprocess,shutil,time,os
p=json.load(sys.stdin);root=Path(p['root']);image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
def sha(f):
 h=hashlib.sha256()
 with Path(f).open('rb') as s:
  for b in iter(lambda:s.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(f,d):
 with f.open('x') as s:json.dump(d,s,indent=2)
assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
contract=json.loads(p['files']['contract.json']['text'])
assert hashlib.sha256(p['files']['contract.json']['text'].encode()).hexdigest()==p['contract_SHA']
jobs={'0032':'/home/lbin/rbf-teacher1337-sequence0032-original-prepared-20261027T2253',
 '0047':'/home/lbin/rbf-teacher1337-sequence0047-original-prepared-20261027T2320',
 '0079':'/home/lbin/rbf-teacher1337-sequence0079-original-prepared-20261027T2220'}
factor='/home/lbin/rbf-original1337-four-raw-factor-source-stable-20261028'
reader=jobs['0032']+'/runtime';reference='/home/lbin/rbf-teacher-final-model-reference-20261028'
for case in contract['cases']:
 meta=Path(jobs[case['sequence']]);assert sha(meta/case['prior_contract_name'])==case['prior_contract_SHA']
 for spec in case['metadata'].values():assert sha(meta/spec['name'])==spec['sha256']
for name,pin in contract['reference_receipts'].items():assert sha(Path(reference)/name)==pin
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines()}
free=shutil.disk_usage(root.parent).free
assert free>max(r['decoded_bytes'] for r in contract['cases'])+8*1024**3+4*1024**2
assert mem['MemAvailable']>8*1024**3
proof=dict(at=time.time(),disk_free=free,MemAvailable=mem['MemAvailable'],CPU_affinity_observed=sorted(os.sched_getaffinity(0)),
 new_resource_caps=False,A100_modified=False,teacher_targets_reexecuted=False,automatic_retry=False)
if p['mode']=='control':
 assert not root.exists();root.mkdir();(root/'output').mkdir()
 for name,spec in p['files'].items():
  assert Path(name).name==name and hashlib.sha256(spec['text'].encode()).hexdigest()==spec['sha256']
  with (root/name).open('x') as s:s.write(spec['text'])
  assert sha(root/name)==spec['sha256']
else:
 assert p['mode']=='launch'
 assert json.loads((root/'software-control-exit.json').read_text())['actual_container_exit_code']==0
 assert not (root/'first-numeric-launch-request.json').exists()
 assert sha(root/'contract.json')==p['contract_SHA']
 assert sha(root/'runner.py')==p['files']['runner.py']['sha256']
 save(root/'first-numeric-launch-request.json',proof)
name=root.name+('-control' if p['mode']=='control' else '-numeric')
assert name not in subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines()
cmd=['docker','run','--detach','--name',name,'--restart=no','--pull=never','--gpus','all','--network','none','--user','1000:1000',
 '--env','PYTHONDONTWRITEBYTECODE=1']
for src,dst,readonly in [(str(root),'/job',True),(str(root/'output'),'/output',False),(factor,'/factor-source',True),(reader,'/reader',True)]:
 cmd+=['--mount','type=bind,src='+src+',dst='+dst+(',readonly' if readonly else '')]
if p['mode']=='launch':
 cmd+=['--mount','type=bind,src='+reference+',dst=/reference,readonly']
 for sid,job in jobs.items():
  cmd+=['--mount','type=bind,src='+job+',dst=/metadata/'+sid+',readonly',
        '--mount','type=bind,src=/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/'+sid+',dst=/sample/'+sid+',readonly']
cmd+=['--entrypoint','/usr/bin/python3.12',image,'-B','/job/runner.py']
cmd+=(['--software-check'] if p['mode']=='control' else ['--contract','/job/contract.json','--contract-sha256',p['contract_SHA']])
proof['command']=cmd
res=subprocess.run(cmd,capture_output=True,text=True)
proof.update(docker_run_exit_code=res.returncode,stdout=res.stdout,stderr=res.stderr)
save(root/(p['mode']+'-observation.json'),proof)
assert res.returncode==0,res.stderr
if p['mode']=='control':
 wait=subprocess.run(['docker','wait',name],capture_output=True,text=True)
 logs=subprocess.run(['docker','logs',name],capture_output=True,text=True)
 save(root/'software-control-exit.json',dict(docker_wait_exit_code=wait.returncode,
  actual_container_exit_code=int(wait.stdout.strip()),stdout=logs.stdout,stderr=logs.stderr))
 assert wait.returncode==0 and wait.stdout.strip()=='0',logs.stderr
proof.update(container_name=name,container_ID=res.stdout.strip())
print(json.dumps(proof))
'''

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['control','launch']);a=ap.parse_args()
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 files={'runner.py':P/'run_original_three_compact_factors_once.py','contract.json':PREP/'contract.json'}
 pins=json.loads((PREP/'preparation.json').read_bytes())
 assert sha(files['runner.py'])==pins['entry_SHA'] and sha(files['contract.json'])==pins['contract_SHA']
 target=PREP/(a.mode+'-SSH-observation.json');assert not target.exists()
 payload=dict(root=ROOT,mode=a.mode,files={n:dict(text=f.read_text(),sha256=sha(f)) for n,f in files.items()},contract_SHA=pins['contract_SHA'])
 if a.mode=='launch':
  control=json.loads((PREP/'control-SSH-observation.json').read_bytes());assert control['actual_SSH_exit_code']==0
  with (PREP/'first-launch-request.json').open('x') as s:json.dump(dict(contract_SHA=pins['contract_SHA'],automatic_retry=False),s)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],
  input=json.dumps(payload),capture_output=True,text=True)
 record=dict(actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,automatic_retry=False)
 with target.open('x') as s:json.dump(record,s,indent=2)
 assert r.returncode==0,r.stderr+' '+r.stdout
 print(r.stdout)

if __name__=='__main__':main()
