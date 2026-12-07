"""Mac byte transport/operational metadata only. Preparation never runs real oracles."""
from pathlib import Path
import argparse,base64,json,shlex,subprocess
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,shutil,datetime,os
p=json.load(sys.stdin);mode=p['mode'];root=Path('/home/lbin/rbf-teacher-single-numeric-pass-source-candidate-20261102');root.mkdir(exist_ok=True)
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(path,v):
 with path.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
old=Path('/home/lbin/rbf-approved-idle0087-Linux-pair-candidate-20261102')
ns=old/'namespace';logical=Path('/Volumes/Data/test/recover-before-fuse');db=old/'work/once/original0087.sqlite'
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
if mode=='prepare':
 files={}
 for name,b64 in p['files'].items():
  assert Path(name).name==name;raw=base64.b64decode(b64,validate=True);compile(raw,name,'exec');target=root/name
  if target.exists():assert target.read_bytes()==raw
  else:target.write_bytes(raw)
  files[name]=hashlib.sha256(raw).hexdigest()
 controls=[]
 for name in ('check_ordered_protocol.py','check_pair_contracts.py'):
  r=subprocess.run([sys.executable,'-B',str(root/name)],capture_output=True,text=True);assert r.returncode==0,r.stderr;controls.append(json.loads(r.stdout))
 spec=__import__('importlib.util',fromlist=['spec_from_file_location']);s=spec.spec_from_file_location('prepare_single_pass_source_only',root/'compare_once.py');entry=spec.module_from_spec(s);s.loader.exec_module(entry)
 pins={}
 for virtual,pin in entry.PINNED.items():
  actual=ns/virtual.relative_to(logical);assert sha(actual)==pin;pins[str(virtual)]=pin
 assert db.stat().st_size==entry.DB_BYTES and sha(db)==entry.DB_SHA
 assert subprocess.check_output(['docker','image','inspect',image,'--format','{{.Id}}'],text=True).strip()==image
 manifest=dict(scope=entry.SCOPE,candidate_files=files,original_source_pins=pins,database_SHA256=entry.DB_SHA,database_bytes=entry.DB_BYTES,original_image=image,real0087_execution_authorized=False,numerical_equivalence_proven=False,existing_tasks_modified=False)
 f=root/'prepared-source-manifest.json';save(f,manifest)
 report=dict(at=datetime.datetime.now().astimezone().isoformat(),manifest=manifest,manifest_SHA256=sha(f),remote_root=str(root),original_database_current_SHA_passed=True,synthetic_controls=controls,real_oracle_or_model_execution=False,new_resource_caps=False)
 save(root/'complete-source-preparation.json',report);print(json.dumps(report));raise SystemExit(0)
manifest=root/'prepared-source-manifest.json';m=json.loads(manifest.read_bytes());assert sha(manifest)==p['manifest_SHA256']
for name,pin in m['candidate_files'].items():assert sha(root/name)==pin
if mode=='launch':
 raw=base64.b64decode(p['authorization'],validate=True);grant=json.loads(raw)
 spec=__import__('importlib.util',fromlist=['spec_from_file_location']);s=spec.spec_from_file_location('validate_one_new_control_scope',root/'compare_once.py');entry=spec.module_from_spec(s);s.loader.exec_module(entry);entry.validate_authority(grant,p['manifest_SHA256'])
 active=subprocess.check_output(['docker','ps','-q'],text=True).split()
 mem={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines()}
 admission=dict(at=datetime.datetime.now().astimezone().isoformat(),active_containers=active,MemAvailable=mem['MemAvailable'],free_bytes=shutil.disk_usage(root).free)
 if active or mem['MemAvailable']<8*1024**3 or mem['MemAvailable']/mem['MemTotal']<0.3 or admission['free_bytes']<2*1024**3:
  print(json.dumps(dict(held=True,admission=admission,execution_attempt_started=False)));raise SystemExit(0)
 assert not (root/'numeric-request.json').exists();assert not (root/'output').exists()
 assert db.stat().st_size==m['database_bytes'] and sha(db)==m['database_SHA256']
 (root/'authorization.json').write_bytes(raw);(root/'output').mkdir()
 cmd=['docker','run','--detach','--name','rbf-teacher-single-numeric-pass-full0087-once-20261102','--restart=no','--pull=never','--read-only','--network=none','--gpus','all','--mount','type=bind,src='+str(ns)+',dst='+str(logical)+',readonly','--mount','type=bind,src='+str(root)+',dst=/candidate,readonly','--mount','type=bind,src='+str(root/'output')+',dst=/output','--mount','type=bind,src='+str(db)+',dst=/input/original0087.sqlite,readonly','--entrypoint=/usr/bin/python3.12',image,'-B','/candidate/supervise_once.py','--manifest','/candidate/prepared-source-manifest.json','--manifest-sha256',p['manifest_SHA256'],'--authorization','/candidate/authorization.json']
 save(root/'numeric-request.json',dict(at=datetime.datetime.now().astimezone().isoformat(),scope=m['scope'],manifest_SHA256=p['manifest_SHA256'],authorization_SHA256=hashlib.sha256(raw).hexdigest(),execution_count=1,automatic_retry=False,admission=admission,command=cmd))
 r=subprocess.run(cmd,text=True,capture_output=True);record=dict(docker_exit=r.returncode,stdout=r.stdout,stderr=r.stderr,automatic_retry=False)
 if r.returncode==0:
  info=json.loads(subprocess.check_output(['docker','inspect',r.stdout.strip()],text=True))[0];record.update(CID=info['Id'],actual_started_UTC=info['State']['StartedAt'],image=info['Image'],name=info['Name'])
 save(root/'numeric-launch.json',record);print(json.dumps(record));raise SystemExit(r.returncode)
assert mode=='collect';launch=json.loads((root/'numeric-launch.json').read_bytes());assert launch['docker_exit']==0
info=json.loads(subprocess.check_output(['docker','inspect',launch['CID']],text=True))[0]
assert info['Id']==launch['CID'] and info['Image']==launch['image']==image and info['State']['StartedAt']==launch['actual_started_UTC'] and info['RestartCount']==0
if info['State']['Running']:
 print(json.dumps(dict(held=True,state=info['State'],collection_attempt_started=False)));raise SystemExit(0)
assert info['State']['Status']=='exited';save(root/'terminal-collection-request.json',dict(at=datetime.datetime.now().astimezone().isoformat(),CID=info['Id'],automatic_retry=False))
files=[]
for q in sorted((root/'output').rglob('*')):
 if not q.is_file():continue
 assert not q.is_symlink();raw=q.read_bytes();files.append(dict(name=str(q.relative_to(root/'output')),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode()))
result=dict(state=info['State'],launch=launch,files=files,full_scope_proof=None,failed_outputs_preserved=True)
if info['State']['ExitCode']==0:
 terminal=json.loads((root/'output/supervision/terminal.json').read_bytes());assert terminal['status']=='completed' and terminal['numeric_exit_code']==terminal['reader_exit_code']==0
 result['full_scope_proof']=json.loads((root/'output/once/complete-pair-readback.json').read_bytes())
print(json.dumps(result))
'''
def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','launch','collect']);ap.add_argument('--authorization',type=Path);a=ap.parse_args();p={'mode':a.mode}
 if a.mode=='prepare':p['files']={n:base64.b64encode((H/n).read_bytes()).decode() for n in ['guarded_single_pass.py','check_ordered_protocol.py','compare_once.py','independent_readback.py','check_pair_contracts.py','supervise_once.py','run_pair_on112_once.py']}
 else:
  prep=json.loads((H/'complete-source-preparation-on112.json').read_bytes());p['manifest_SHA256']=prep['manifest_SHA256']
  if a.mode=='launch':assert a.authorization is not None;p['authorization']=base64.b64encode(a.authorization.read_bytes()).decode()
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
 if r.returncode:
  with (H/(a.mode+'-transport-failure.json')).open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,automatic_retry=False),f,indent=2)
  raise RuntimeError(r.stderr)
 v=json.loads(r.stdout)
 if v.get('held'):print(json.dumps(v));return
 if a.mode=='prepare':
  with (H/'complete-source-preparation-on112.json').open('x') as f:json.dump(v,f,indent=2)
  print(json.dumps({k:x for k,x in v.items() if k not in ('manifest','synthetic_controls')},ensure_ascii=False));return
 if a.mode=='launch':
  with (H/'authorized-once-numeric-launch.json').open('x') as f:json.dump(v,f,indent=2)
  print(json.dumps(v));return
 out=Path('/Volumes/Data/test/recover-before-fuse/teacher-single-numeric-pass-full0087-terminal-collection-20261102');out.mkdir()
 for x in v['files']:
  rel=Path(x['name']);assert not rel.is_absolute() and '..' not in rel.parts;q=out/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(base64.b64decode(x['data'],validate=True));x['data']=base64.b64encode(q.read_bytes()).decode()
 verify="import sys,json,base64,hashlib;p=json.load(sys.stdin);\nfor r in p['files']:\n b=base64.b64decode(r['data'],validate=True);assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']\nprint(json.dumps(dict(all_saved_files_full_SHA_on112=True,files=[{k:r[k] for k in ('name','bytes','sha256')} for r in p['files']])))"
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps({'files':v['files']}),capture_output=True,text=True);assert r.returncode==0,r.stderr
 (out/'saved-files-SHA-readback-on112.json').write_text(r.stdout+'\n')
 with (out/'complete-collection.json').open('x') as f:json.dump({k:x for k,x in v.items() if k!='files'},f,indent=2)
 print(json.dumps(dict(output=str(out),exit_code=v['state']['ExitCode'],files=len(v['files']),complete_proof_present=v['full_scope_proof'] is not None)))
if __name__=='__main__':main()
