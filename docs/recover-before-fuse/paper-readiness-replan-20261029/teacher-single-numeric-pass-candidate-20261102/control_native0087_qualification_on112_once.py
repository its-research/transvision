"""Mac orchestration/opaque transport only; all SHA and qualification on112.
New specific authorization required. No current Task, source or container mutation.
"""
from pathlib import Path
import argparse
import base64
import json
import shlex
import subprocess

HERE=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import base64,datetime,hashlib,importlib.util,json,os,shutil,subprocess,sys
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-native0087-full-entry-preparation-20261102')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def save(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)
plan_path=root/'qualification-input-lock.json'
assert sha(plan_path)==p['qualification_plan_SHA256']=='d8807e48a89142a26ef7c7b55a24bcc9136c018dc715f4a7baa0c40de8b4a487'
plan=json.loads(plan_path.read_bytes());prepared=json.loads((root/'preparation.json').read_bytes())
sources=prepared['existing_source_paths'];candidate=root/'candidate';base=root/'base'
for folder,records in [(candidate,plan['qualification_sources']),(base,plan['base_sources'])]:
 for name,pin in records.items():assert sha(folder/name)==pin
spec=importlib.util.spec_from_file_location('native_qualification_scope_only',candidate/'native0087_qualification_once.py')
scope=importlib.util.module_from_spec(spec);spec.loader.exec_module(scope)
image=plan['container_image']
if p['mode']=='launch':
 raw=base64.b64decode(p['authorization'],validate=True);grant=json.loads(raw)
 scope.authority(grant,p['qualification_plan_SHA256'])
 active=subprocess.check_output(['docker','ps','-q'],text=True).split()
 memory={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()}
 free=shutil.disk_usage(root).free
 gpu_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 observation=dict(at=datetime.datetime.now().astimezone().isoformat(),active_containers=active,
  MemAvailable=memory['MemAvailable'],free_bytes=free,GPU_compute_processes=gpu_processes)
 if active or gpu_processes or memory['MemAvailable']<8*1024**3 or memory['MemAvailable']/memory['MemTotal']<0.3 or free<5968659603:
  print(json.dumps(dict(held=True,execution_attempt_started=False,observation=observation)));raise SystemExit(0)
 assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
 # Re-read existing bytes before the single attempt; no input copying or unpacking.
 mappings={'/input/runtime-and-references.tar.gz':Path(sources['runtime'])}
 for logical in plan['input_files']:
  if logical.startswith('/archives/'):mappings[logical]=Path(sources['archive_root'])/logical.removeprefix('/archives/')
  elif logical.startswith('/references/'):mappings[logical]=Path(sources['references'])/logical.removeprefix('/references/')
  elif logical.startswith('/baseline/'):mappings[logical]=Path(sources['baseline'])/logical.removeprefix('/baseline/')
 for logical,pin in plan['input_files'].items():assert sha(mappings[logical])==pin
 assert not (root/'numeric-request.json').exists() and not (root/'output').exists()
 (root/'authorization.json').write_bytes(raw);output=root/'output';output.mkdir()
 admission=dict(purpose='independent_teacher_single_pass_numeric',resource_admission_passed=True,
  container_image=image,input_manifest_sha256=plan['input_manifest_SHA256'],
  single_pass_source_closure_sha256=plan['driver_source_lock_SHA256'],
  CPU_affinity=sorted(os.sched_getaffinity(0)),reserved_shared_disk_bytes=5368709120,
  new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,host_resource_observation=observation)
 save(output/'resource-admission.json',admission)
 cmd=['docker','run','--detach','--name','rbf-teacher-native0087-full-entry-once-20261102',
  '--restart=no','--pull=never','--read-only','--network=none','--gpus','all','--user','1000:1000']
 for src,dst,writable in [(candidate,'/candidate',False),(base,'/base',False),(plan_path,'/qualification-input-lock.json',False),
  (root/'authorization.json','/authorization.json',False),(sources['runtime'],'/input/runtime-and-references.tar.gz',False),
  (sources['archive_root'],'/archives',False),(sources['references'],'/references',False),
  (sources['baseline'],'/baseline',False),(output,'/output',True)]:
  cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+('' if writable else ',readonly')]
 cmd+=['--entrypoint=/usr/bin/python3.12',image,'-B','/candidate/native0087_qualification_once.py',
  '--plan','/qualification-input-lock.json','--plan-sha256',p['qualification_plan_SHA256'],'--authorization','/authorization.json']
 save(root/'numeric-request.json',dict(qualification_plan_SHA256=p['qualification_plan_SHA256'],
  authorization_SHA256=sha(root/'authorization.json'),command=cmd,execution_count=1,automatic_retry=False))
 run=subprocess.run(cmd,capture_output=True,text=True)
 result=dict(docker_exit=run.returncode,stdout=run.stdout,stderr=run.stderr,automatic_retry=False)
 if run.returncode==0:
  info=json.loads(subprocess.check_output(['docker','inspect',run.stdout.strip()],text=True))[0]
  result.update(CID=info['Id'],image=info['Image'],actual_started_UTC=info['State']['StartedAt'])
 save(root/'numeric-launch.json',result);print(json.dumps(result));raise SystemExit(run.returncode)
assert p['mode']=='collect'
launch=json.loads((root/'numeric-launch.json').read_bytes());assert launch['docker_exit']==0
info=json.loads(subprocess.check_output(['docker','inspect',launch['CID']],text=True))[0]
assert info['Id']==launch['CID'] and info['Image']==launch['image']==image
assert info['State']['StartedAt']==launch['actual_started_UTC'] and info['RestartCount']==0
if info['State']['Running']:
 print(json.dumps(dict(held=True,collection_attempt_started=False,state=info['State'])));raise SystemExit(0)
assert info['State']['Status']=='exited'
save(root/'terminal-collection-request.json',dict(CID=info['Id'],automatic_retry=False))
output=root/'output';paths=[]
# Preserve small evidence only; materialized database/source/runtime inputs stay on112.
for folder in [output,output/'attempt',output/'attempt/sequence-output',output/'attempt/sequence-output/single-pass-evidence']:
 if folder.is_dir():
  paths.extend(q for q in folder.iterdir() if q.is_file() and q.suffix in ('.json','.log','.bin'))
files=[];total=0
for q in sorted(set(paths)):
 assert not q.is_symlink();size=q.stat().st_size;total+=size
 assert size<=32*1024**2 and total<=64*1024**2
 b=q.read_bytes();files.append(dict(name=str(q.relative_to(output)),bytes=size,
  sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()))
proof=None
if info['State']['ExitCode']==0:
 terminal=json.loads((output/'qualification-terminal.json').read_bytes())
 assert terminal['numeric_exit']==terminal['reader_exit']==0 and terminal['failure'] is None
 proof=json.loads((output/'native0087-readback.json').read_bytes())
print(json.dumps(dict(launch=launch,state=info['State'],files=files,qualification_proof=proof,
 large_inputs_not_transferred_or_deleted=True,full46_teacher_accepted=False)))
'''

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['launch','collect'])
    ap.add_argument('--authorization',type=Path);a=ap.parse_args()
    prep=json.loads((HERE/'native0087-full-entry-preparation-on112.json').read_bytes())
    payload=dict(mode=a.mode,qualification_plan_SHA256=prep['qualification_plan_SHA256'])
    if a.mode=='launch':
        assert a.authorization is not None
        payload['authorization']=base64.b64encode(a.authorization.read_bytes()).decode()
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
    if r.returncode:
        with (HERE/('native0087-'+a.mode+'-transport-failure.json')).open('x') as f:
            json.dump(dict(exit=r.returncode,stderr=r.stderr,automatic_retry=False),f)
        raise RuntimeError(r.stderr)
    value=json.loads(r.stdout)
    if value.get('held'):print(json.dumps(value));return
    if a.mode=='launch':
        with (HERE/'native0087-authorized-numeric-launch.json').open('x') as f:json.dump(value,f,indent=2)
        print(json.dumps(value));return
    output=Path('/Volumes/Data/test/recover-before-fuse/teacher-native0087-full-entry-terminal-collection-20261102')
    output.mkdir()
    for row in value['files']:
        rel=Path(row['name']);assert not rel.is_absolute() and '..' not in rel.parts
        path=output/rel;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:f.write(base64.b64decode(row['data'],validate=True))
        row['data']=base64.b64encode(path.read_bytes()).decode()
    verify="import sys,json,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_SHA_verified_on112=True,files=[{k:r[k] for k in ['name','bytes','sha256']} for r in p['files']])))"
    v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -B -c '+shlex.quote(verify)],input=json.dumps(dict(files=value['files'])),capture_output=True,text=True)
    assert v.returncode==0,v.stderr
    with (output/'saved-files-SHA-readback-on112.json').open('x') as f:f.write(v.stdout+'\n')
    with (output/'complete-collection.json').open('x') as f:
        json.dump({k:v for k,v in value.items() if k!='files'},f,indent=2)
    print(json.dumps(dict(output=str(output),exit_code=value['state']['ExitCode'],
        files=len(value['files']),qualification_proof_present=value['qualification_proof'] is not None)))

if __name__=='__main__':main()
