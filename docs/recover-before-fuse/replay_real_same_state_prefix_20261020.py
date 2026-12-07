"""Original-source main prefix replay; no recovery-off intervention or production edits."""
import pathlib,json,hashlib,sqlite3,sys,types,time,datetime,shutil,os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
BASE=pathlib.Path(__file__).resolve().parent
ORIGINAL=pathlib.Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-final-refit-full-train-forest-independent-byte-factor-v1-20261004/rbf/seed3407/rank0-unpack/rank-0/0000')
SOURCE=pathlib.Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-priority-export-consumer-v1-20261005/source')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(ORIGINAL/'plan.json')=='127970dca9ecaf0f159a86862c0b6c9a464af344896dfd9fbcc63fa8b4f99478'
plan=json.loads((ORIGINAL/'plan.json').read_text())
for n,h in plan['source_sha256'].items():assert sha(SOURCE/n)==h,n
DB=ORIGINAL/'sequence-0.sqlite';expected='ed91a6ccae01537e91fe93e367f1dcdac25321177803e0f28fecf6dda1f97e79';assert sha(DB)==expected
OUT=BASE/'F-real-same-state-prefix-replay-20261020';assert not OUT.exists();assert shutil.disk_usage(BASE).free>8*1024**3;OUT.mkdir()
for name,rel in [('transvision','transvision'),('transvision.models','transvision/models'),('transvision.models.event_track_v2x','transvision/models/event_track_v2x')]:
 m=types.ModuleType(name);m.__path__=[str(SOURCE/rel)];sys.modules[name]=m
from transvision.models.event_track_v2x.exclusive_completion_tracking import ExclusiveCompletionTracker,PersistentExclusiveCompletionConfig
from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection,PaperForestTrackingConfig
from transvision.models.event_track_v2x.identity_forest import IdentityNode
original=sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1',uri=True)
config=PersistentExclusiveCompletionConfig(state=PaperForestTrackingConfig(**plan['configuration']['state']),**plan['configuration']['limits'])
tracker=ExclusiveCompletionTracker(OUT/'prefix.sqlite',sequence_id='0000',config=config);rows=[];previous=0
try:
 for ordinal,event_id,request,predraw,auditraw in original.execute('select ordinal,event_id,request,prediction,audit from events where ordinal<6 order by ordinal'):
  pred,audit=json.loads(predraw),json.loads(auditraw);count=audit['observation_count'];obs=[]
  for raw, in original.execute('select raw from observations where i>=? and i<? order by i',(previous,count)):
   v=json.loads(raw);v['node']=IdentityNode(**v['node']);obs.append(RawIdentityDetection(**v))
  started=time.monotonic();result=tracker.step(obs,audit['appended_rows'],frame_id=pred['frame_id'],reference_us=pred['box_reference_timestamp_us'],decision_us=pred['decision_timestamp_us'],event_id=event_id,cache_ingestion=audit['cache_ingestion'],scorer_binding=audit['scorer_binding'])
  record={'event':ordinal,'wall_seconds':time.monotonic()-started,'prediction_exact':result.prediction_json==predraw,'audit_exact':result.audit_json==auditraw};rows.append(record);print(json.dumps(record),flush=True)
  (OUT/'progress.json').write_text(json.dumps(rows,indent=2)+'\n');assert record['prediction_exact'] and record['audit_exact'],('original prefix mismatch',ordinal)
  previous=count
 digest=tracker.close();tracker=None
 for n,h in plan['source_sha256'].items():assert sha(SOURCE/n)==h,n
 assert sha(DB)==expected
 (OUT/'receipt.json').write_text(json.dumps({'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'events':rows,'database_sha256':digest,'original_database_sha256':expected,'source_files':plan['source_sha256'],'status':'prefix_replayed_exact','intervention_executed':False,'scientific_acceptance':False},indent=2)+'\n')
except BaseException as exc:
 (OUT/'failure.json').write_text(json.dumps({'error':repr(exc),'events':rows,'scientific_acceptance':False},indent=2)+'\n');raise
finally:
 if tracker is not None:tracker.close()
 original.close()
