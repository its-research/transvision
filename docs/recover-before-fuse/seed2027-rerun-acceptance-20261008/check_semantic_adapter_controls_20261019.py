import sys,json,tempfile,hashlib
from pathlib import Path
from types import SimpleNamespace
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/seed2027-rerun-acceptance-20261008');sys.path.insert(0,str(p))
from semantic_sequence_adapter_candidate import verify_sequence,ORDER
with tempfile.TemporaryDirectory() as directory:
 db=Path(directory)/'input';db.write_bytes(b'control only; not a replay database')
 expected=dict(sequence_id='s',database_sha256=hashlib.sha256(db.read_bytes()).hexdigest(),events=2,nodes=3);admission=SimpleNamespace(events={'s':[1,2]})
 def make(fail=None,wrong=None):
  calls=[]
  def fn(name):
   def run(*a,**kw):
    calls.append(name)
    if name==fail:raise ValueError('injected failure')
    return dict(events=1 if name==wrong else 2,rows=3,observations=3,states=5,sequence_id='s',complete_original_sequence=True,all_203_features_and_world_state_values_bound_to_raw_cache=True,all_contexts_bound_to_exact_first_arrival_history=True)
   return run
  return calls,{name:fn(name) for name in ORDER}
 cases=[];calls,oracles=make();logs=[];result=verify_sequence(db,expected,admission=admission,oracles=oracles,observer=logs.append);assert calls==list(ORDER) and result['all_five_frozen_oracles_returned'] and not result['full_forest_accepted'];cases.append('all five in original order')
 for failure in ORDER:
  calls,oracles=make(fail=failure)
  try:verify_sequence(db,expected,admission=admission,oracles=oracles,observer=lambda x:None)
  except ValueError:pass
  else:raise AssertionError('failure accepted')
  assert calls==list(ORDER[:ORDER.index(failure)+1]);assert db.exists();cases.append('reject '+failure+' exception')
 for wrong in ORDER:
  calls,oracles=make(wrong=wrong)
  try:verify_sequence(db,expected,admission=admission,oracles=oracles,observer=lambda x:None)
  except AssertionError:pass
  else:raise AssertionError('wrong coverage accepted')
  cases.append('reject '+wrong+' coverage')
 from load_frozen_semantic_oracles_candidate import load
 cls,real=load();assert set(real)==set(ORDER);cases.append('unchanged frozen source imports and original tolerances')
 out=dict(cases=cases,passed=len(cases),source_sha256={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ['semantic_sequence_adapter_candidate.py','load_frozen_semantic_oracles_candidate.py']},scope='orchestration controls and frozen imports only; no real database semantics',real_semantic_database_audits=0)
 with (p/'semantic-adapter-local-controls-20261019.json').open('x') as f:json.dump(out,f,indent=2)
 print(json.dumps(out))
