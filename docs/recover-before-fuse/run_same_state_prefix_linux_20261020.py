import sys,pathlib,json,hashlib,base64,os,subprocess,shutil,time,datetime,types,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()=='4cdd6191507210306b3fb4f1dc3e459f5af1eba42a14bacf4edaa7954f75b405';payload=json.loads(raw)
root=pathlib.Path('/home/lbin/rbf-same-state-prefix-20261020');assert not root.exists();assert not subprocess.check_output(['docker','ps','-q'],text=True).strip();assert shutil.disk_usage(root.parent).free>8*1024**3+4*len(raw)
root.mkdir();(root/'payload.json').write_bytes(raw);del raw;source=root/'runtime';out=root/'output';out.mkdir();tracker=None
try:
 for name,entry in payload['files'].items():
  rel=pathlib.Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  content=base64.b64decode(entry['base64']);assert hashlib.sha256(content).hexdigest()==entry['sha256'];p=source/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
 for name,rel in [('transvision','transvision'),('transvision.models','transvision/models'),('transvision.models.event_track_v2x','transvision/models/event_track_v2x')]:
  m=types.ModuleType(name);m.__path__=[str(source/rel)];sys.modules[name]=m
 sys.path.insert(0,'/home/lbin/rbf-independent-native-20261011/cpu312-torch241/site')
 import torch,numpy
 assert not torch.cuda.is_available()
 from transvision.models.event_track_v2x.exclusive_completion_tracking import ExclusiveCompletionTracker,PersistentExclusiveCompletionConfig
 from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection,PaperForestTrackingConfig
 from transvision.models.event_track_v2x.identity_forest import IdentityNode,digest
 admission={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'python':sys.version,'torch':torch.__version__,'numpy':numpy.__version__,'CUDA_available':torch.cuda.is_available(),'free_bytes':shutil.disk_usage(root).free,'allowed_cpus':sorted(os.sched_getaffinity(0)),'scope':payload['scope']};(out/'admission.json').write_text(json.dumps(admission,indent=2));print(json.dumps({'stage':'admitted',**admission}),flush=True)
 cfg=payload['configuration'];config=PersistentExclusiveCompletionConfig(state=PaperForestTrackingConfig(**cfg['state']),**cfg['limits']);tracker=ExclusiveCompletionTracker(out/'prefix.sqlite',sequence_id='0000',config=config);records=[]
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
 for name,entry in payload['files'].items():assert hashlib.sha256((source/name).read_bytes()).hexdigest()==entry['sha256']
 receipt={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'prefix_replayed_exact','database_sha256':dbsha,'events':records,'source_files_verified':len(payload['files']),'original_database_sha256':payload['original_database_sha256'],'intervention_executed':False,'scientific_acceptance':False};(out/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
except BaseException as e:
 (out/'failure.json').write_text(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'error':repr(e),'traceback':traceback.format_exc(),'scientific_acceptance':False},indent=2));raise
finally:
 if tracker is not None:tracker.close()
