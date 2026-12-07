"""Bounded synthetic multi-root history control; no production inputs, training, or cap changes."""
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import datetime,hashlib,json,random,sqlite3,time
from load_exact_state_kernel_raw_v2 import build
P=Path(__file__).resolve().parent

def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def make(module):
 db=sqlite3.connect(':memory:');db.executescript('CREATE TABLE prefixes(h,parent,depth,choice,root,previous_root,jumps,sha);CREATE TABLE observations(i,raw,score,state_us,source,node_id);CREATE TABLE states(h INTEGER PRIMARY KEY,payload);')
 k=module.ExactStateKernel();k.db=db;k.cache=OrderedDict();k.row_cache=OrderedDict();k.state_updates=0;k.sequence_id='synthetic_multiroot'
 k.config=SimpleNamespace(prefix_cache_entries=4096,state=SimpleNamespace(max_replay_operations=65536,birth_score=.3,prune_score=.05,max_age_us=2000000,survival_per_second=.9,process_noise=.1,ci_weight=.5))
 return k

def main():
 start=time.monotonic();original,oa=build('original');candidate,ca=build('candidate');assert {n for n in oa if oa[n]!=ca[n]}=={'kernel:_predict'}
 rng=random.Random(1337);cases=[];comparisons=0
 for scenario in range(32):
  old,new=make(original),make(candidate);roots=[];latest={};late=0;newly_eligible=0;eligible=set();digest=hashlib.sha256()
  for i in range(24):
   root=i if i<3 or rng.random()<.15 else rng.choice(roots)
   if root==i:roots.append(i)
   previous=latest.get(root);arrival=i*200000;state=max(0,arrival-rng.choice([0,0,100000,400000,1000000]));late+=int(previous is not None and state < latest[root][1])
   score=[.1,.2,.6,.8][rng.randrange(4)] if i>2 else .1
   if score>=.3 and root not in eligible:eligible.add(root);newly_eligible+=1
   features=[0.0]*203;features[138+(root%3)]=1.0
   raw={'sequence_id':'synthetic_multiroot','node':{'node_id':str(i),'source_id':i%2,'information_us':arrival,'arrival_us':arrival,'frame_id':str(i)},'detection_index':i,'state_us':state,'mean':[rng.uniform(-3,3),rng.uniform(-3,3),0,4,2,1,rng.uniform(-3.14,3.14),1,0],'covariance':original.np.eye(9).tolist(),'score':score,'features':features,'source_cache_sha256':'0'*64}
   for k in [old,new]:
    k.db.execute('INSERT INTO observations VALUES(?,?,?,?,?,?)',(i,canonical(raw),score,state,i%2,str(i)))
    k.db.execute('INSERT INTO prefixes VALUES(?,?,?,?,?,?,?,?)',(i+1,i or None,i+1,0,root,previous[0] if previous else None,'[]','0'*64))
   latest[root]=(i+1,state)
   for reference in [arrival,arrival+3000000]:
    a,b=old._predict(i+1,reference),new._predict(i+1,reference);assert canonical(a)==canonical(b),(scenario,i,reference);digest.update(canonical(a).encode());comparisons+=1
   assert old.state_updates<=65536 and new.state_updates<=65536
  # Materialize deferred states using the unchanged state operator and compare all terminal root states.
  for handle,_ in latest.values():assert canonical(old._ensure_state(handle))==canonical(new._ensure_state(handle)),(scenario,handle)
  cases.append({'scenario':scenario,'observations':24,'roots':len(roots),'late_observations':late,'roots_reaching_birth_threshold':newly_eligible,'all_outputs_byte_exact':True,'all_terminal_root_states_byte_exact':True,'output_digest':digest.hexdigest(),'original_state_updates':old.state_updates,'candidate_state_updates_after_full_materialization':new.state_updates})
  old.db.close();new.db.close()
 result={'at':datetime.datetime.now().astimezone().isoformat(),'fixed_seed':1337,'synthetic_scenarios':cases,'output_comparisons':comparisons,'all_passed':True,'wall_seconds':time.monotonic()-start,'entry_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'loader_sha256':hashlib.sha256((P/'load_exact_state_kernel_raw_v2.py').read_bytes()).hexdigest(),'cap':65536,'real_data_used':False,'real_data_retry_executed':False,'source_or_active_task_modified':False,'full_sequence_qualified':False,'production_failure_resolved':False,'formal_cost_measurement':False}
 with (P/'synthetic-multiroot-late-history-result.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:result[k] for k in ['output_comparisons','all_passed','wall_seconds','real_data_used','production_failure_resolved']}))
if __name__=='__main__':main()
