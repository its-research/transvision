"""Synthetic-only groups/output parity and rejection controls. No full dataset qualification."""
from pathlib import Path
import ast,datetime,hashlib,importlib.util,json,random,sqlite3,statistics,time
P=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda x:x.tolist())
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def database(n,seed,kind=None,single_root=False):
 rng=random.Random(seed);db=sqlite3.connect(':memory:');db.executescript('CREATE TABLE observations(i,raw);CREATE TABLE prefixes(h,parent,depth,choice,root,previous_root);CREATE TABLE potentials(i,p);');labels=[];latest={}
 for i in range(n):
  choice=-1 if i==0 or (not single_root and rng.random()<.25) else rng.randrange(i);root=i if choice==-1 else labels[choice];labels.append(root);previous=latest.get(root);latest[root]=i+1
  features=[0.0]*203;features[138+(root%3)]=1.0
  row={'node':{'source_id':i%2,'frame_id':'frame'+str(i//2),'node_id':str(i),'information_us':i*100000,'arrival_us':i*100000},'state_us':max(0,i*100000-rng.choice([0,50000,200000])),'mean':[float(i),0,0,4,2,1,.1,1,0],'covariance':[[float(a==b) for b in range(9)] for a in range(9)],'score':.6 if i%3 else .2,'features':features}
  if kind=='duplicate_slot' and i==2:row['node']['source_id']=0;row['node']['frame_id']='frame0'
  db.execute('INSERT INTO observations VALUES(?,?)',(i,canonical(row)));db.execute('INSERT INTO prefixes VALUES(?,?,?,?,?,?)',(i+1,i or None,i+1,choice,root,previous));db.execute('INSERT INTO potentials VALUES(?,?)',(i,choice))
 if kind=='wrong_root':db.execute('UPDATE prefixes SET root=999 WHERE h=?',(n,))
 if kind=='wrong_previous':db.execute('UPDATE prefixes SET previous_root=999 WHERE h=?',(n,))
 if kind=='wrong_depth':db.execute('UPDATE prefixes SET depth=999 WHERE h=?',(n,))
 if kind=='unsupported_choice':db.execute('DELETE FROM potentials WHERE i=?',(n-1,))
 if kind=='cycle':db.execute('UPDATE prefixes SET parent=? WHERE h=?',(n,n))
 if kind=='missing_prefix':db.execute('DELETE FROM prefixes WHERE h=?',(n,))
 return db

def main():
 prep=json.loads((P/'candidate-preparation.json').read_bytes());old=Path(prep['qualified_query_cache_source']);new=Path(prep['candidate_source']);assert sha(old)==prep['qualified_query_cache_SHA256'] and sha(new)==prep['candidate_SHA256']
 original=load('old_slot_oracle',old);candidate=load('new_slot_oracle',new);assert original.ATOL==original.RTOL==candidate.ATOL==candidate.RTOL==1e-8
 cfg={'process_noise':.1,'ci_weight':.5,'survival_per_second':.9,'birth_score':.3,'prune_score':.05,'max_age_us':2000000};comparisons=outputs=0
 for scenario in range(20):
  n=8+scenario;db=database(n,1337+scenario);a,b=original.Kernel(db,None),candidate.Kernel(db,None)
  for h in range(1,n+1):assert canonical(a.groups(h))==canonical(b.groups(h));comparisons+=1
  assert canonical(a.outputs(n,n*100000,cfg,'synthetic',n*100000))==canonical(b.outputs(n,n*100000,cfg,'synthetic',n*100000));outputs+=1;db.close()
 rejects=[]
 for kind in ['duplicate_slot','wrong_root','wrong_previous','wrong_depth','unsupported_choice','cycle','missing_prefix']:
  db=database(8,1337,kind,True);outcomes=[]
  for module in [original,candidate]:
   try:module.Kernel(db,None).groups(8)
   except AssertionError:outcomes.append('rejected')
   else:outcomes.append('accepted')
  assert outcomes==['rejected','rejected'],(kind,outcomes);rejects.append(kind);db.close()
 db=database(768,2027,None,True);a,b=original.Kernel(db,None),candidate.Kernel(db,None);assert canonical(a.groups(768))==canonical(b.groups(768));timings={'original':[],'candidate':[]}
 for repeat in range(5):
  order=[('original',a),('candidate',b)] if repeat%2==0 else [('candidate',b),('original',a)]
  for name,k in order:
   start=time.perf_counter()
   for _ in range(10):result=k.groups(768)
   timings[name].append(time.perf_counter()-start)
 assert canonical(a.groups(768))==canonical(b.groups(768));db.close()
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'qualified_original_sha256':sha(old),'candidate_sha256':sha(new),'synthetic_groups_comparisons':comparisons,'synthetic_output_comparisons':outputs,'group_and_output_bytes_exact':True,'same_rejection_controls':rejects,'warm_group_only_microbenchmark':{'history_rows':768,'calls_per_repeat':10,'repeats':5,'seconds':timings,'median_speedup':statistics.median(timings['original'])/statistics.median(timings['candidate']),'scope':'synthetic groups validation only, concurrent host load, not complete oracle/replay speed or formal same-resource evidence'},'real_database_used':False,'fresh_history_or_num_math_changed':False,'original_RTOL_ATOL':[1e-8,1e-8],'active_process_modified':False,'full_sequence_qualified':False,'formal_cost_evidence':False}
 with (P/'synthetic-slot-equivalence-result.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:result[k] for k in ['synthetic_groups_comparisons','synthetic_output_comparisons','group_and_output_bytes_exact','same_rejection_controls','warm_group_only_microbenchmark','real_database_used','full_sequence_qualified']}))
if __name__=='__main__':main()
