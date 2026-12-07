"""Preserve original failed0010 outputs; no numerical rerun, source7 stream or deletion.

Mac only stores/transports bytes. Hash every original file on112; return small
files and logs, preserve any large decoded scratch in place. Never call the
success-only collector or convert this failure into a qualified sequence.
"""
from pathlib import Path
import argparse,base64,datetime,json,shlex,subprocess
P=Path(__file__).absolute().parent
CID='6df35b02d4e69abc70eda246f400688ca1ab4e1a46490eb0455661fdef55bac1'
REMOTE=r'''
from pathlib import Path
import sys,json,subprocess,hashlib,base64,datetime,shutil
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
x=json.loads(subprocess.check_output(['docker','inspect',p['cid']],text=True))[0]
assert x['Id']==p['cid'] and x['State']['StartedAt']=='2026-10-31T17:27:37.328963459Z'
assert x['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb' and x['RestartCount']==0
assert x['State']['Status']=='exited' and x['State']['ExitCode']==1 and not x['State']['OOMKilled']
assert x['State']['FinishedAt']=='2026-10-31T21:11:01.970633007Z'
def identity(path):
 s=path.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
def pin(path):
 before=identity(path);h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 assert identity(path)==before
 return dict(bytes=before[2],sha256=h.hexdigest(),stable_identity=before)
manifest=root/'source-stage-manifest.json';assert pin(manifest)['sha256']=='49f39b5609ffea3cf248987f5b4e39bb30b598789395c763a27a7f7b7a5893a1'
contract=root/'sequence0010-payload-cache-retry-contract.json';assert pin(contract)['sha256']=='a9691827cc196a87e92b68f0adf7437727bee2b0763ced2632828335555ae469'
for spec in json.loads(manifest.read_bytes())['files']:
 q=root/spec['name'];assert not any(z.is_symlink() for z in (q,*q.parents))
 s=pin(q);assert (s['bytes'],s['sha256'])==(spec['bytes'],spec['sha256'])
files={};large=[];total=0
for q in sorted(root.rglob('*')):
 assert not q.is_symlink()
 if not q.is_file():continue
 s=pin(q);name=str(q.relative_to(root))
 if s['bytes']>2*1024**2:large.append(dict(name=name,**s));continue
 total+=s['bytes'];assert total<=24*1024**2
 raw=q.read_bytes();assert len(raw)==s['bytes'] and hashlib.sha256(raw).hexdigest()==s['sha256']
 files[name]=dict(**s,base64=base64.b64encode(raw).decode())
logs=subprocess.run(['docker','logs',p['cid']],capture_output=True,check=True)
for name,raw in [('numeric.stdout.log',logs.stdout),('numeric.stderr.log',logs.stderr)]:
 assert len(raw)<=2*1024**2 and name not in files
 files[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
y=json.loads(subprocess.check_output(['docker','inspect',p['cid']],text=True))[0];assert x['State']==y['State']
start=datetime.datetime.fromisoformat(x['State']['StartedAt'][:26]+'+00:00');end=datetime.datetime.fromisoformat(x['State']['FinishedAt'][:26]+'+00:00')
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),container={k:x[k] for k in ['Id','Image','Name','Args','State','RestartCount']},actual_attempt_wall_seconds=(end-start).total_seconds(),files=files,large_preserved_remote=large,source_root=str(root),disk_free_bytes=shutil.disk_usage(root).free,terminal_success=False,original_six_report_present=(root/'output/verification/sequence-numeric-result.json').is_file(),factor_report_present=(root/'output/verification/original-factors.json').is_file(),source7_stream_not_started=True,numeric_or_model_reexecuted=False,source_deleted=False,full_scoped_acceptance=False,automatic_retry=False)))
'''
VERIFY=r'''
import sys,json,base64,hashlib
p=json.load(sys.stdin)
for name,s in p['files'].items():
 raw=base64.b64decode(s['base64'],validate=True);assert len(raw)==s['bytes'] and hashlib.sha256(raw).hexdigest()==s['sha256']
print(json.dumps({'all_saved_small_files_SHA_rechecked_on112':True,'files':{n:{k:s[k] for k in ['bytes','sha256']} for n,s in p['files'].items()},'Mac_SHA_work':False,'full_scoped_acceptance':False}))
'''
def call(code,payload):
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),capture_output=True,text=True,timeout=240)
 assert r.returncode==0,r.stderr
 return json.loads(r.stdout)
def save(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output.absolute()
 assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not any(q.is_symlink() for q in (out,*out.parents));out.mkdir()
 try:
  r=call(REMOTE,{'cid':CID});save(out/'remote-failure-inventory-and-payload.json',r)
  for name,s in r['files'].items():
   rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
   path=out/'readback'/rel;path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('xb') as f:f.write(base64.b64decode(s['base64'],validate=True))
  payload={'files':{n:dict(bytes=s['bytes'],sha256=s['sha256'],base64=base64.b64encode((out/'readback'/n).read_bytes()).decode()) for n,s in r['files'].items()}}
  seal=call(VERIFY,payload);save(out/'all-small-files-SHA-readback.json',seal)
  save(out/'failure-preservation-complete.json',dict(container=r['container'],actual_attempt_wall_seconds=r['actual_attempt_wall_seconds'],all_saved_small_files_SHA_rechecked_on112=True,small_files=list(r['files']),large_preserved_remote=r['large_preserved_remote'],original_six_report_present=r['original_six_report_present'],factor_report_present=r['factor_report_present'],full_scoped_acceptance=False,source7_stream_not_started=True,scientific_attempt_retried=False,source_deleted=False))
  print(json.dumps({'failure_preservation_complete':True,'output':str(out),'wall_seconds':r['actual_attempt_wall_seconds'],'small_files':list(r['files']),'large_preserved_remote':r['large_preserved_remote'],'six_report_present':r['original_six_report_present'],'factor_report_present':r['factor_report_present'],'disk_free_bytes':r['disk_free_bytes'],'full_scoped_acceptance':False}))
 except BaseException as e:
  save(out/'preservation-observation-error.json',dict(error_type=type(e).__name__,scientific_attempt_retried=False,outputs_preserved=True));raise
