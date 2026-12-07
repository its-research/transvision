"""Frozen full tracker baseline/candidate event parity, not real-cohort acceptance."""
import ast,hashlib,json,os,pathlib,sys,types
ROOT=pathlib.Path('/job/runtime')
# Match registered bootstrap package loading; avoid unrelated top-level imports.
for name,rel in [('transvision','transvision'),('transvision.models','transvision/models'),('transvision.models.event_track_v2x','transvision/models/event_track_v2x')]:
 m=types.ModuleType(name);m.__path__=[str(ROOT/rel)];sys.modules[name]=m
import numpy as np
from transvision.models.event_track_v2x.forest_tracking import PaperForestTrackingConfig,RawIdentityDetection
from transvision.models.event_track_v2x.identity_forest import IdentityNode
from transvision.models.event_track_v2x.recovery_off_tracking import RecoveryOffConfig,RecoveryOffTracker
from transvision.models.event_track_v2x.recovery_off_tracking import HistoryRestriction
from transvision.models.event_track_v2x import threaded_action_adapter as adapter
frozen=pathlib.Path('/job/frozen-recovery_off_tracking.py').read_bytes()
assert hashlib.sha256(frozen).hexdigest()=='4525e65a2a85a37c19aa5618a8cd5993d271fa4650266fbe3dcc61c1b3d465b2'
manifest=json.loads(pathlib.Path('/job/combined-overlay-manifest.json').read_text())
for name,expected in manifest['files'].items():
 if name.endswith('.py'):
  assert hashlib.sha256((ROOT/'transvision/models/event_track_v2x'/name).read_bytes()).hexdigest()==expected
cls=next(n for n in ast.parse(frozen).body if isinstance(n,ast.ClassDef) and n.name=='HistoryRestriction')
method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='kernel_choice')
namespace={}
exec(compile(ast.Module(body=[method],type_ignores=[]),'pinned-frozen-kernel-choice','exec'),namespace)
original=namespace['kernel_choice']
combined_method=HistoryRestriction.kernel_choice
calls=0
native_calls={0:0,1:0}
projection_calls={0:0,1:0}
active_arm=0
original_wrap=adapter.wrap_action_factors
def counted_wrap(factors):
 result=original_wrap(factors)
 if result is not factors:native_calls[active_arm]+=1
 return result
adapter.wrap_action_factors=counted_wrap
def counted(self,kernel,handle,root):
 global calls
 calls+=1;projection_calls[active_arm]+=1
 return combined_method(self,kernel,handle,root)

def obs(name,source=0,time=1000000,arrival=None):
 features=np.zeros(203);features[138],features[200],features[201]=1,.8,.8
 return RawIdentityDetection('0003',IdentityNode(name,source,time,time+10 if arrival is None else arrival,name),0,time,[0.,0.,1.,4.,2.,1.5,0.,0.,0.],np.eye(9)*.2,.8,features,'a'*64)
checks=0
for threads in (1,2,4,8,16,32,64):
 for width in (1,4):
  for budget in (0,100):
   config=RecoveryOffConfig(state=PaperForestTrackingConfig(active_limit=width,expansion_budget=budget,decision_mode='all-legal-hamming',max_model_regret=1.))
   paths=[pathlib.Path('/output')/f't{threads}-w{width}-b{budget}-{kind}.sqlite' for kind in ('base','candidate')]
   trackers=[RecoveryOffTracker(p,sequence_id='0003',config=config) for p in paths]
   events=[([obs('a'),obs('separate',1),obs('c',time=1010000)],[((-1,0.),),((-1,0.),),((-1,0.),(0,-10.))],1100000,{}),([obs('bridge',1,900000,1200000)],[((-1,-3.),(1,1.),(2,1.))],1300000,{'rescored_rows':[(2,((-1,-20.),(0,20.)))]}),([],[],1400000,{})]
   try:
    for ordinal,(raw,rows,clock,kwargs) in enumerate(events):
     results=[]
     for mode,t in enumerate(trackers):
      for key in ('RBF_THREADED_ACTION_LIBRARY','RBF_THREADED_ACTION_THREADS'):os.environ.pop(key,None)
      active_arm=mode
      if mode:os.environ.update(RBF_THREADED_ACTION_LIBRARY='/output/native.so',RBF_THREADED_ACTION_THREADS=str(threads))
      HistoryRestriction.kernel_choice=counted if mode else original
      results.append(t.step(raw,rows,frame_id=str(ordinal),event_id=str(ordinal),reference_us=clock,decision_us=clock,**kwargs))
     assert results[0].prediction_json==results[1].prediction_json
     assert results[0].audit==results[1].audit
     checks+=1
     if ordinal==1:
      # Exercise the real immutable database restore after component merge.
      for mode,t in enumerate(trackers):
       prediction_sha=results[mode].prediction['commit_sha256'];database_sha=t.close()
       trackers[mode]=RecoveryOffTracker.open(paths[mode],expected_prediction_sha256=prediction_sha,expected_database_sha256=database_sha)
   finally:
    for t in trackers:t.close()
assert calls>0 and native_calls[1]>0
assert native_calls[0]==0 and projection_calls[0]==0
result={'passed':True,'paired_events':checks,'projection_calls':calls,'per_arm_native_calls':native_calls,'per_arm_projection_calls':projection_calls,'threads':[1,2,4,8,16,32,64],'combined_source_manifest':manifest,'close_reopen_after_merge':True,'scope':'combined native action and history projection candidate versus pinned original: synthetic merge/rescore/close-reopen/empty-event parity','real_seed2027_qualified':False,'full_replay_qualified':False}
pathlib.Path('/output/combined-runtime-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
