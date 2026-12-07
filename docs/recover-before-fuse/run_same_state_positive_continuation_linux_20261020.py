import sys,pathlib,json,hashlib,base64,os,subprocess,shutil,time,datetime,types,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()=='72a1e9606098b5e9f3b4ef51cd28fd1172341d503b95c93bd3f5222085e32a0d';payload=json.loads(raw)
base=pathlib.Path('/home/lbin/rbf-same-state-prefix-20261020');root=pathlib.Path('/home/lbin/rbf-same-state-positive-continuation-20261020');assert not root.exists();assert not subprocess.check_output(['docker','ps','-q'],text=True).strip();assert shutil.disk_usage(root.parent).free>8*1024**3+4*len(raw)
original_payload=json.loads((base/'payload.json').read_bytes());source=base/'runtime'
for name,entry in original_payload['files'].items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==entry['sha256']
sealed=base/'output/prefix.sqlite';expected='2dfcaf788377a67c1b2b81c5f4a3234a4dc938a1de0f082fd21b24815fb10df8';assert hashlib.sha256(sealed.read_bytes()).hexdigest()==expected
for suffix in ['-journal','-wal','-shm']:assert not pathlib.Path(str(sealed)+suffix).exists()
root.mkdir();out=root/'output';out.mkdir();(root/'payload.json').write_bytes(raw);shutil.copyfile(sealed,out/'positive.sqlite');assert hashlib.sha256((out/'positive.sqlite').read_bytes()).hexdigest()==expected
tracker=None
try:
 for name,rel in [('transvision','transvision'),('transvision.models','transvision/models'),('transvision.models.event_track_v2x','transvision/models/event_track_v2x')]:
  m=types.ModuleType(name);m.__path__=[str(source/rel)];sys.modules[name]=m
 sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cpu312-torch241/site')
 import torch,numpy
 assert not torch.cuda.is_available()
 from transvision.models.event_track_v2x.exclusive_completion_tracking import ExclusiveCompletionTracker,PersistentExclusiveCompletionConfig
 from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection,PaperForestTrackingConfig
 from transvision.models.event_track_v2x.identity_forest import IdentityNode,digest
 admission={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'python':sys.version,'torch':torch.__version__,'numpy':numpy.__version__,'CUDA_available':torch.cuda.is_available(),'free_bytes':shutil.disk_usage(root).free,'allowed_cpus':sorted(os.sched_getaffinity(0)),'scope':'Unchanged original-source continuation events6..9 from independently verified event5 snapshot; no intervention.'};(out/'admission.json').write_text(json.dumps(admission,indent=2));print(json.dumps({'stage':'admitted',**admission}),flush=True)
 import sqlite3
 db=sqlite3.connect('file:'+str(sealed)+'?mode=ro&immutable=1',uri=True);head=json.loads(db.execute('select prediction from events where ordinal=5').fetchone()[0])['commit_sha256'];db.close()
 tracker=ExclusiveCompletionTracker.open(out/'positive.sqlite',expected_prediction_sha256=head,expected_database_sha256=expected);records=[]
 for e in payload['events']:
  predraw=bytes.fromhex(e['prediction_hex']);auditraw=bytes.fromhex(e['audit_hex']);pred=json.loads(predraw);audit=json.loads(auditraw);obs=[]
  for original in e['observations']:
   v=dict(original);v['node']=IdentityNode(**v['node']);obs.append(RawIdentityDetection(**v))
  print(json.dumps({'stage':'event_begin','event':e['ordinal']}),flush=True);start=time.monotonic()
  result=tracker.step(obs,audit['appended_rows'],frame_id=pred['frame_id'],reference_us=pred['box_reference_timestamp_us'],decision_us=pred['decision_timestamp_us'],event_id=e['event_id'],cache_ingestion=audit['cache_ingestion'],scorer_binding=audit['scorer_binding'])
  r={'event':e['ordinal'],'wall_seconds':time.monotonic()-start,'prediction_exact':result.prediction_json==predraw,'audit_exact':result.audit_json==auditraw,'request_exact':tracker.db.execute('select request from events where ordinal=?',(e['ordinal'],)).fetchone()[0]==e['request']};records.append(r);(out/'progress.json').write_text(json.dumps(records,indent=2));print(json.dumps(r),flush=True)
  if not all(r[k] for k in ['prediction_exact','audit_exact','request_exact']):
   (out/f"event-{e['ordinal']}-actual-prediction.json").write_bytes(result.prediction_json);(out/f"event-{e['ordinal']}-actual-audit.json").write_bytes(result.audit_json);raise AssertionError(('prefix parity',e['ordinal']))
 dbsha=tracker.close();tracker=None
 for name,entry in original_payload['files'].items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==entry['sha256']
 receipt={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'positive_continuation_exact','database_sha256':dbsha,'events':records,'source_files_verified':len(original_payload['files']),'parent_snapshot_unchanged':hashlib.sha256(sealed.read_bytes()).hexdigest()==expected,'original_database_sha256':expected,'intervention_executed':False,'scientific_acceptance':False};(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
except BaseException as e:
 (out/'failure.json').write_text(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'error':repr(e),'traceback':traceback.format_exc(),'scientific_acceptance':False},indent=2));raise
finally:
 if tracker is not None:tracker.close()
