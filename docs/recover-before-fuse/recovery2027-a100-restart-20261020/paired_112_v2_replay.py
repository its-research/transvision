"""All 452 real events: combined native action and historical projection versus frozen baseline.
This validates optimization parity, not GPU model forward or full 46-sequence acceptance.
"""
import ast,pathlib,sys,types,json,hashlib,time,os,shutil,threading,datetime
ROOT=pathlib.Path('/job/runtime')
# Verify the complete frozen/candidate package before importing executable code.
manifest=json.loads(pathlib.Path('/job/runtime-package-manifest.json').read_text())
for relative,expected_sha in manifest['files'].items():
 p=pathlib.Path(relative)
 assert not p.is_absolute() and '..' not in p.parts
 assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==expected_sha,relative
assert hashlib.sha256(pathlib.Path('/job/real2027-plan.json').read_bytes()).hexdigest()=='8b7c6a72a33e20f5192941cddfd9286a12f0b2f42f159661cfbbfcadc8a491ec'
assert hashlib.sha256(pathlib.Path('/job/real2027-inputs/context-validation.json').read_bytes()).hexdigest()=='eda6b81af53f9899ac808ea3a27cf12b716cdfdc5093e26dc925f18d1ca526b1'
for name,rel in [('transvision','transvision'),('transvision.models','transvision/models'),('transvision.models.event_track_v2x','transvision/models/event_track_v2x')]:
 m=types.ModuleType(name);m.__path__=[str(ROOT/rel)];sys.modules[name]=m
import numpy as np
from transvision.models.event_track_v2x.forest_tracking import RawIdentityDetection,PaperForestTrackingConfig
from transvision.models.event_track_v2x.identity_forest import IdentityNode
from transvision.models.event_track_v2x.recovery_off_tracking import RecoveryOffConfig,RecoveryOffTracker
from transvision.models.event_track_v2x.recovery_off_tracking import HistoryRestriction
from transvision.models.event_track_v2x import threaded_action_adapter as adapter
frozen=pathlib.Path('/job/frozen-recovery_off_tracking.py').read_bytes()
assert hashlib.sha256(frozen).hexdigest()=='4525e65a2a85a37c19aa5618a8cd5993d271fa4650266fbe3dcc61c1b3d465b2'
cls=next(n for n in ast.parse(frozen).body if isinstance(n,ast.ClassDef) and n.name=='HistoryRestriction')
method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='kernel_choice')
namespace={}
exec(compile(ast.Module(body=[method],type_ignores=[]),'pinned-frozen-kernel-choice','exec'),namespace)
original_kernel_choice=namespace['kernel_choice']
from incremental_projection_candidate import projected_kernel_choice
combined_kernel_choice=projected_kernel_choice
from prepared_threaded_factors_v2_candidate import PreparedThreadedFactors, METRICS
from indexed_observation_slots_candidate import install as install_indexed
from transvision.models.event_track_v2x.persistent_component_store import _Namespace
original_execute=_Namespace.execute
native_calls={0:0,1:0};active_arm=0
original_wrap=adapter.wrap_action_factors
def counted_wrap(factors):
 value=PreparedThreadedFactors(factors,"/output/native.so",8) if active_arm else factors
 if value is not factors:native_calls[active_arm]+=1
 return value
adapter.wrap_action_factors=counted_wrap

OUT=pathlib.Path('/output');lock=threading.Lock();state={'stage':'input_readback','completed_events':0};done=threading.Event()
from durable_eta_log_candidate import DurableETALog
from storage_stage_eta_candidate import StageETA
eta=DurableETALog(OUT/'eta.jsonl',attempt_id=json.loads(pathlib.Path('/job/qualification-contract.json').read_text())['eta_extension']['attempt_id'],max_bytes=67108864)
stage=StageETA('paired_real_replay',total=452,unit='paired_events')
def emit(**fields):
 with lock:
  state.update(fields)
  r=dict(state,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),ETA_seconds=None,ETA_reason='heterogeneous replay event costs; no reliable remaining time')
  evidence=stage.report(state['completed_events'],outcome='completed' if state['stage']=='completed' else None)
  if evidence['outcome'] is None:
   evidence.update(eta_seconds=None,eta_unknown_reason='heterogeneous event costs; early events cannot predict slow historical search',eta_method='unknown; no extrapolation from early events')
  evidence['actual_event_state']=dict(state)
  eta.emit(evidence)
 print(json.dumps(r),flush=True)
def heartbeat():
 while not done.wait(60):emit(observation='process heartbeat only; event completion unchanged')
emit(observation='verification begins; no paired event completed')
threading.Thread(target=heartbeat,daemon=True).start()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
trackers=[]
try:
 raw=pathlib.Path('/job/real2027-inputs/raw-observations.jsonl');assert sha(raw)=='1caf3ae225e490dcfc4bc59bb60dcad0c30f37f17469cb711f1f894748d72300'
 context=json.loads(pathlib.Path('/job/real2027-inputs/context-validation.json').read_text());assert context['passed'] and context['rows']==21278 and context['context_indices_exact']
 ep=pathlib.Path('/job/real2027-inputs/sequence0002-events.json');fp=pathlib.Path('/job/real2027-inputs/sequence0002-frozen-logits.json')
 assert sha(ep)=='3c2db2445be9c26c9f9c657731278e025d840937df40e86b21709ffd3f03cb13';assert sha(fp)=='b2a6a3833d730c5feb8bdc7dc3e5705f6fba63a38858a683acfdb93a53b28b68'
 events=json.loads(ep.read_text());factors=json.loads(fp.read_text());plan=json.loads(pathlib.Path('/job/real2027-plan.json').read_text());config=RecoveryOffConfig(state=PaperForestTrackingConfig(**plan['configuration']['state']),**plan['configuration']['limits'])
 assert len(events)==452 and len(factors)==21278
 groups={}
 for line in raw.open():
  r=json.loads(line);v=r['observation'];v['node']=IdentityNode(**v['node']);obs=RawIdentityDetection(**v);f=factors[r['row']];assert obs.node.node_id==f['node_id']
  a=np.asarray(f['logits'],dtype=np.float64);m=float(a.max());w=a-(m+float(np.log(np.exp(a-m).sum())))
  parents=[-1]+f['context_indices'][:-1];groups.setdefault(r['event_index'],[]).append((obs,tuple(zip(parents,map(float,w)))))
 for name in ('baseline','threaded'):trackers.append(RecoveryOffTracker(OUT/(name+'.sqlite'),sequence_id='0002',config=config))
 timings=[];counts=[]
 for index,e in enumerate(events):
  assert shutil.disk_usage(OUT).free>8*1024**3,'disk free floor reached; preserve partial outputs'
  group=groups.get(index,[]);raws=[x[0] for x in group];rows=[x[1] for x in group];results=[];seconds=[]
  for mode,t in enumerate(trackers):
   os.environ.pop('RBF_THREADED_ACTION_LIBRARY',None);os.environ.pop('RBF_THREADED_ACTION_THREADS',None)
   active_arm=mode
   _Namespace.execute=original_execute
   if mode:install_indexed(_Namespace)
   HistoryRestriction.kernel_choice=combined_kernel_choice if mode else original_kernel_choice
   emit(stage='event_begin',event_index=index,event_id=e['event_id'],arm=('baseline','threaded')[mode],event_seconds=None,observation='actual event entry')
   start=time.monotonic();result=t.step(raws,rows,**{k:e[k] for k in ('frame_id','reference_us','decision_us','event_id')});seconds.append(time.monotonic()-start);results.append(result)
   emit(stage='event_end',event_seconds=seconds[-1],native_metrics=dict(METRICS),observation='actual event returned')
  assert results[0].prediction_json==results[1].prediction_json,('prediction mismatch',index)
  assert results[0].audit==results[1].audit,('audit mismatch',index)
  timings.append({'event_index':index,'baseline_seconds':seconds[0],'threaded_seconds':seconds[1]});counts.append(results[0].audit['action_search_steps'])
  with (OUT/'paired-events.jsonl').open('a') as f:
   f.write(json.dumps(dict(timings[-1],prediction_sha256=hashlib.sha256(results[0].prediction_json).hexdigest(),action_search_steps=counts[-1]))+'\n');f.flush();os.fsync(f.fileno())
  emit(stage='paired_event_verified',completed_events=index+1,observation='prediction bytes and full audit equal')
 assert native_calls[0]==0 and native_calls[1]>0
 db_shas=[t.close() for t in trackers];trackers=[]
 result={'passed':True,'paired_events':len(timings),'total_search_steps':sum(counts),'database_sha256':db_shas,'factor_scope':'identical admitted float64 log-softmax reference factors, not fresh GPU forward','real_seed2027_reference_replay_parity':True,'candidate':'combined native action and history projection','native_threads':8,'per_arm_native_calls':native_calls,'full_46_sequence_acceptance':False,'four_GPU_resource_admitted':False,'timings':timings}
 (OUT/'paired-replay-result.json').write_text(json.dumps(result,indent=2));emit(stage='completed')
except BaseException as error:
 (OUT/'failure.json').write_text(json.dumps({'type':type(error).__name__,'message':str(error),'progress':state},indent=2));raise
finally:
 for t in trackers:
  try:t.close()
  except Exception:pass
 done.set()
 eta.close()
