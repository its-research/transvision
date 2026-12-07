"""Synthetic-only exact-operator checks; no production database or failed event replay."""
import datetime,hashlib,json,sqlite3
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
from load_exact_state_kernel_raw_v2 import build
P=Path(__file__).resolve().parent

def encode(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def kernel(module,scores,times,reference):
 db=sqlite3.connect(':memory:')
 db.executescript('CREATE TABLE prefixes(h,parent,depth,choice,root,previous_root,jumps,sha);CREATE TABLE observations(i,raw,score,state_us,source,node_id);CREATE TABLE states(h INTEGER PRIMARY KEY,payload);')
 for i,(score,t) in enumerate(zip(scores,times)):
  features=[0.0]*203;features[138]=1.0
  raw={'sequence_id':'synthetic','node':{'node_id':str(i),'source_id':i%2,'information_us':t,'arrival_us':t,'frame_id':str(i)},'detection_index':i,'state_us':t,'mean':[float(i),0,0,4,2,1,0,1,0],'covariance':module.np.eye(9).tolist(),'score':score,'features':features,'source_cache_sha256':'0'*64}
  db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?)',(i,encode(raw),score,t,i%2,str(i)))
  db.execute('INSERT INTO prefixes VALUES(?,?,?,?,?,?,?,?)',(i+1,i or None,i+1,0,0,i or None,'[]','0'*64))
 k=module.ExactStateKernel();k.db=db;k.cache=OrderedDict();k.row_cache=OrderedDict();k.state_updates=0;k.sequence_id='synthetic'
 k.config=SimpleNamespace(prefix_cache_entries=4096,state=SimpleNamespace(max_replay_operations=65536,birth_score=.3,prune_score=.05,max_age_us=2000000,survival_per_second=.9,process_noise=.1,ci_weight=.5))
 return k

def main():
 original,oa=build('original');candidate,ca=build('candidate');assert {k for k in oa if oa[k]!=ca[k]}=={'kernel:_predict'}
 cases=[('below_birth',[.1],[0],0,0),('eligible',[.6],[0],0,1),('expired',[.6],[0],3000000,0),('decayed',[.6],[0],30000000,0),('ordered_CI',[.6,.7],[0,1000000],1000000,1),('late_CI',[.6,.7,.8],[0,1000000,500000],1000000,1),('late_below_birth',[.1,.2,.15],[0,1000000,500000],1000000,0)]
 results=[]
 for name,scores,times,reference,count in cases:
  old=kernel(original,scores,times,reference);new=kernel(candidate,scores,times,reference)
  a=old._predict(len(scores),reference);b=new._predict(len(scores),reference)
  assert encode(a)==encode(b) and len(a)==count
  if count==0:assert new.state_updates==0 and old.state_updates>0
  else:assert new.state_updates==old.state_updates
  results.append({'case':name,'outputs_byte_exact':True,'output_count':count,'original_state_updates':old.state_updates,'candidate_state_updates':new.state_updates})
  # A filtered raw history remains usable if a later admitted observation makes it eligible.
  if name=='late_below_birth':
   assert encode(new._ensure_state(3))==encode(old._ensure_state(3))
  old.db.close();new.db.close()
 for mode,module in [('original',original),('candidate',candidate)]:
  k=kernel(module,[.6],[0],0);k.state_updates=65536
  try:k._charge_state()
  except ValueError as e:assert str(e)=='branch-state work cap exceeded; transaction not committed'
  else:raise AssertionError('cap bypass')
  k.db.close()
 result={'at':datetime.datetime.now().astimezone().isoformat(),'synthetic_cases':results,'cap_65536_enforced_both':True,'filtered_history_later_reconstruction_equal':True,'all_non_predict_function_AST_equal':True,'loader_global_dependencies_checked':original.checked_source_global_dependencies,'entry_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'loader_sha256':hashlib.sha256((P/'load_exact_state_kernel_raw_v2.py').read_bytes()).hexdigest(),'real_input_or_database_used':False,'failed_production_event_replayed':False,'production_failure_resolved':False,'real_committed_control_retry_authorized':False}
 out=P/'synthetic-state-operator-checks.json'
 with out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'synthetic_cases_passed':len(results),'cap_enforced':True,'real_data_retry_executed':False}))
if __name__=='__main__':main()
