"""First0025 source check with unchanged checker in its original path namespace."""
from pathlib import Path
import json,base64,subprocess,shlex,datetime
D=Path(__file__).resolve().parent
E=D.parent/'teacher3407-3090-optimized-restart-20261029'
REMOTE=r'''
from pathlib import Path
import json,sys,hashlib,base64,tempfile,subprocess,datetime,os,shutil
p=json.load(sys.stdin);image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
i=json.loads(subprocess.check_output(['docker','image','inspect',image],text=True))[0];assert i['Id']==image
assert i['Config'].get('User','') in ('','root','0','0:0',str(os.getuid()),str(os.getuid())+':'+str(os.getgid()))
size=sum(len(base64.b64decode(v,validate=True)) for v in p['files'].values())+sum(len(base64.b64decode(v,validate=True)) for v in p['artifacts'].values());assert shutil.disk_usage('/tmp').free>size+8589934592
root=Path(tempfile.mkdtemp(prefix='rbf-0025-original-source-first-'));B=Path('/Volumes/Data/test/recover-before-fuse');entry=root/'entry';entry.mkdir()
for name,encoded in p['files'].items():
 assert Path(name).name==name;(entry/name).write_bytes(base64.b64decode(encoded,validate=True))
raw=base64.b64decode(p['checker'],validate=True);assert hashlib.sha256(raw).hexdigest()=='4cc3f07fef0433ddc2caa81567d2af67f0a795bdd0103f8963c3900fb14d8869';checker=root/'audit_registered_partial_targets.py';checker.write_bytes(raw)
downloaded={}
for name,encoded in p['artifacts'].items():
 raw=base64.b64decode(encoded,validate=True);registered=p['registered'][name];assert len(raw)==registered['bytes'] and hashlib.sha256(raw).hexdigest()==registered['sha256'];(root/name).write_bytes(raw);downloaded[name]=dict(path=str(B/name),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
snapshot=dict(kind='teacher3407_registered_partial_bytes_preservation_v1',task_id='18abed2123c14d63ac411ec7ea6ba611',final_completed_task_collection_still_required=True,full46_source_join_still_required=True,scientific_acceptance=False,sequences={'0025':dict(quartet_complete=True,reported_sequence_matches=True,child_reports_success=True)},downloaded=downloaded);(root/'snapshot.json').write_text(json.dumps(snapshot))
name='rbf-0025-original-source-first-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S')
args=['docker','run','--name',name,'--network','none','--read-only','--entrypoint','python','-v',str(root)+':'+str(B),image,'-B',str(B/'audit_registered_partial_targets.py'),'--snapshot',str(B/'snapshot.json'),'--output',str(B/'checked')]
(root/'actual-container-start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),args=args,source_checker_unmodified=True),indent=2))
r=subprocess.run(args,capture_output=True,text=True);(root/'container.stdout.log').write_text(r.stdout);(root/'container.stderr.log').write_text(r.stderr);(root/'actual-container-exit.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=r.returncode,container=name),indent=2))
result=dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_stage=str(root),container_name=name,remote_source_and_all_results_preserved=True,original0004_failed_attempt_not_retried=True,no_GPU_model_or_oracle_execution=True)
if r.returncode==0:
 proof=(root/'checked/unchanged-original30-partial-source-check.json').read_bytes();result.update(proof_base64=base64.b64encode(proof).decode(),proof_sha256=hashlib.sha256(proof).hexdigest())
print(json.dumps(result))
'''
assert not (D/'0025-first-original-source-check-start.json').exists()
files={f.name:base64.b64encode(f.read_bytes()).decode() for f in (E/'entry').iterdir() if f.is_file() and f.suffix in ('.py','.json')}
art={f.name:base64.b64encode(f.read_bytes()).decode() for f in (D/'readback').iterdir()}
proof=json.loads((D/'0025-four-artifact-remote-SHA-readback.json').read_text());(D/'0025-first-original-source-check-start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),scope='First0025 original30 source/report verification under existing remaining45 acceptance authorization;unchanged original checker/image;0004held',automatic_retry=False))+'\n')
payload=dict(files=files,artifacts=art,checker=base64.b64encode((E/'audit_registered_partial_targets.py').read_bytes()).decode(),registered=proof['artifacts'])
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=150)
if r.returncode:
 (D/'0025-first-original-source-check-transport-failure.json').write_text(json.dumps(dict(exit_code=r.returncode,stderr=r.stderr,stdout=r.stdout,automatic_retry=False),indent=2)+'\n');raise RuntimeError(r.stderr)
x=json.loads(r.stdout)
if 'proof_base64' in x:(D/'0025-unchanged-original30-source-check.json').write_bytes(base64.b64decode(x.pop('proof_base64'),validate=True))
(D/'0025-first-original-source-check-remote-result.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x));assert x['exit_code']==0,'First0025 check failed;all evidence preserved;no automatic retry'
