"""Apply the unchanged original partial checker to four first-time report sets."""
from pathlib import Path
import base64,datetime,json,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent
IDS=['0001','0005','0008','0032']
REMOTE=r'''
from pathlib import Path
import base64,datetime,hashlib,json,shutil,subprocess,sys,tempfile
p=json.load(sys.stdin);assert p['sequences']==['0001','0005','0008','0032'];assert shutil.disk_usage('/tmp').free>8589934592
old=Path('/tmp/rbf-0030-original-source-first-zzh7_ue7');checker=old/'audit_registered_partial_targets.py';raw=checker.read_bytes();assert hashlib.sha256(raw).hexdigest()=='4cc3f07fef0433ddc2caa81567d2af67f0a795bdd0103f8963c3900fb14d8869'
root=Path(tempfile.mkdtemp(prefix='rbf-new4-original30-source-first-'));B=Path('/Volumes/Data/test/recover-before-fuse');shutil.copytree(old/'entry',root/'entry');(root/checker.name).write_bytes(raw);downloaded={}
for name,encoded in p['artifacts'].items():
 assert Path(name).name==name;raw=base64.b64decode(encoded,validate=True);r=p['registered'][name];assert len(raw)==r['bytes'] and hashlib.sha256(raw).hexdigest()==r['sha256'];(root/name).write_bytes(raw);downloaded[name]=dict(path=str(B/name),bytes=len(raw),sha256=r['sha256'])
snapshot=dict(kind='teacher3407_registered_partial_bytes_preservation_v1',task_id='18abed2123c14d63ac411ec7ea6ba611',final_completed_task_collection_still_required=True,full46_source_join_still_required=True,scientific_acceptance=False,sequences={sid:dict(quartet_complete=True,reported_sequence_matches=True,child_reports_success=True) for sid in p['sequences']},downloaded=downloaded);(root/'snapshot.json').write_text(json.dumps(snapshot))
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';assert json.loads(subprocess.check_output(['docker','image','inspect',image],text=True))[0]['Id']==image
name='rbf-new4-original30-source-first-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S');args=['docker','run','--name',name,'--read-only','--network','none','--entrypoint','python','-v',str(root)+':'+str(B),image,'-B',str(B/checker.name),'--snapshot',str(B/'snapshot.json'),'--output',str(B/'checked')]
(root/'start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),args=args)));r=subprocess.run(args,capture_output=True,text=True);(root/'stdout.log').write_text(r.stdout);(root/'stderr.log').write_text(r.stderr);(root/'exit.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=r.returncode)))
x=dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr,remote_stage=str(root),container=name,checker_unmodified=True,original0004_not_retried=True,new_model_or_oracle_execution=False)
if r.returncode==0:
 proof=(root/'checked/unchanged-original30-partial-source-check.json').read_bytes();x.update(proof=base64.b64encode(proof).decode(),proof_bytes=len(proof),proof_sha256=hashlib.sha256(proof).hexdigest())
print(json.dumps(x))
'''
assert not (D/'first-original-source-check-start.json').exists()
registered=json.loads((D/'16-artifact-complete-SHA-readback.json').read_text())
payload=dict(sequences=IDS,registered=registered['artifacts'],artifacts={f.name:base64.b64encode(f.read_bytes()).decode() for f in (D/'readback').iterdir() if f.is_file()})
with (D/'first-original-source-check-start.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),sequences=IDS,scope='Original report-only acceptance under existing remaining45 authorization',automatic_retry=False),f,indent=2)
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=180)
with (D/'first-original-source-check-transport.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr;x=json.loads(r.stdout)
if 'proof' in x:
 with (D/'new4-unchanged-original30-source-check.json').open('xb') as f:f.write(base64.b64decode(x.pop('proof'),validate=True))
with (D/'first-original-source-check-result.json').open('x') as f:json.dump(x,f,indent=2)
print(json.dumps(x));assert x['exit_code']==0,'Preserve failure; no automatic retry'
