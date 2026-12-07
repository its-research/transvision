from pathlib import Path
import json,base64,shlex,subprocess,datetime
D=Path(__file__).resolve().parent
E=D.parent/'teacher3407-3090-optimized-restart-20261029'
files={f.name:base64.b64encode(f.read_bytes()).decode() for f in (E/'entry').iterdir() if f.is_file() and f.suffix in ('.py','.json')}
assert sum(len(s) for s in files.values())<64*1024**2
artifacts={f.name:base64.b64encode(f.read_bytes()).decode() for f in (D/'readback').iterdir()}
remote=r'''
import sys,json,tempfile,pathlib,base64,hashlib,runpy,contextlib,io
p=json.load(sys.stdin)
with tempfile.TemporaryDirectory(prefix='rbf-0004-source-report-check-') as t:
 root=pathlib.Path(t);entry=root/'entry';entry.mkdir()
 for name,encoded in p['files'].items():
  assert pathlib.Path(name).name==name;(entry/name).write_bytes(base64.b64decode(encoded,validate=True))
 checker=root/'audit_registered_partial_targets.py';checker.write_bytes(base64.b64decode(p['checker'],validate=True))
 downloaded={}
 for name,encoded in p['artifacts'].items():
  raw=base64.b64decode(encoded,validate=True);registered=p['registered'][name];assert len(raw)==registered['bytes'] and hashlib.sha256(raw).hexdigest()==registered['sha256']
  f=root/name;f.write_bytes(raw);downloaded[name]=dict(path=str(f),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 snapshot=dict(kind='teacher3407_registered_partial_bytes_preservation_v1',task_id='18abed2123c14d63ac411ec7ea6ba611',final_completed_task_collection_still_required=True,full46_source_join_still_required=True,scientific_acceptance=False,sequences={'0004':dict(quartet_complete=True,reported_sequence_matches=True,child_reports_success=True)},downloaded=downloaded)
 sp=root/'snapshot.json';sp.write_text(json.dumps(snapshot));sys.argv=[str(checker),'--snapshot',str(sp),'--output',str(root/'checked')]
 buf=io.StringIO()
 with contextlib.redirect_stdout(buf):runpy.run_path(str(checker),run_name='__main__')
 proof=(root/'checked/unchanged-original30-partial-source-check.json').read_bytes()
 print(json.dumps(dict(summary=json.loads(buf.getvalue()),proof_base64=base64.b64encode(proof).decode(),proof_sha256=hashlib.sha256(proof).hexdigest(),full_artifact_SHA_checked_again_on112=True,no_model_or_oracle_execution=True)))
'''
proof=json.loads((D/'0004-four-artifact-remote-SHA-readback.json').read_text())
payload=dict(files=files,artifacts=artifacts,checker=base64.b64encode((D/'audit_partial_remote_path_candidate.py').read_bytes()).decode(),registered=proof['artifacts'])
assert not (D/'source-check-start-pathfix.json').exists();(D/'source-check-start-pathfix.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),scope='unchanged original30 report/source conditions on112 only',automatic_retry=False))+'\n')
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=90)
if r.returncode:
 (D/'source-check-failure-pathfix.json').write_text(json.dumps(dict(stderr=r.stderr,stdout=r.stdout,automatic_retry=False),indent=2)+'\n');raise RuntimeError(r.stderr)
x=json.loads(r.stdout);(D/'0004-unchanged-original30-source-check-pathfix.json').write_bytes(base64.b64decode(x.pop('proof_base64'),validate=True));(D/'source-check-remote-readback-pathfix.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x))
