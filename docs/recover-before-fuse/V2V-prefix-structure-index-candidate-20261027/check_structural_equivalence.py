"""Bounded branching fixtures, fresh arithmetic equality, and malformed-prefix rejection."""
import importlib.util,sqlite3,json,random,hashlib,datetime,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 old=load('baseline',P.parent/'V2V-fresh-state-query-cache-candidate-20261027/oracle_query_cache_candidate.py');new=load('candidate',P/'oracle_prefix_structure_candidate.py')
 assert hashlib.sha256((P/'oracle_prefix_structure_candidate.py').read_bytes()).hexdigest()=='43c3d1cbd828931ccd4e6ca48bda91d262299ed0e4ad0fc45d3d8ff3d4e34636'
 c=sqlite3.connect(':memory:');c.executescript('CREATE TABLE observations(i INTEGER PRIMARY KEY,raw TEXT);CREATE TABLE prefixes(h INTEGER PRIMARY KEY,parent INTEGER,depth INTEGER,choice INTEGER,root INTEGER,previous_root INTEGER);CREATE TABLE potentials(i INTEGER,p INTEGER);')
 rng=random.Random(7813);n=48
 for i in range(n):
  mean=[float(i)/20,1.,2.,4.,2.,1.,.02*i,.1,.2];features=[0.]*203;features[138]=1.
  row={'state_us':i*100000,'node':{'source_id':i%2,'frame_id':str(i//4),'node_id':str(i),'information_us':i*100000,'arrival_us':i*100000},'mean':mean,'covariance':np.eye(9).tolist(),'score':.7,'features':features}
  c.execute('INSERT INTO observations VALUES(?,?)',(i,json.dumps(row)))
  c.executemany('INSERT INTO potentials VALUES(?,?)',[(i,j) for j in range(-1,i)])
 c.execute('INSERT INTO prefixes VALUES(0,NULL,0,NULL,NULL,NULL)')
 handles={0:[0]};h=0
 for depth in range(1,n+1):
  handles[depth]=[]
  for _ in range(14):
   parent=rng.choice(handles[depth-1]);k=old.Kernel(c,None);groups,labels=k.groups(parent);i=depth-1
   slot=lambda row:(row['node']['source_id'],row['node']['frame_id'])
   choices=[-1]+[j for j in range(i) if all(slot(row)!=slot(k.rows[i]) for row in groups[labels[j]])]
   choice=rng.choice(choices);root=i if choice==-1 else labels[choice]
   previous=None;cursor=parent
   while cursor:
    record=c.execute('SELECT h,parent,depth,choice,root,previous_root FROM prefixes WHERE h=?',(cursor,)).fetchone()
    if record[4]==root:previous=cursor;break
    cursor=record[1]
   h+=1;c.execute('INSERT INTO prefixes VALUES(?,?,?,?,?,?)',(h,parent,depth,choice,root,previous));handles[depth].append(h)
 baseline=old.Kernel(c,None);candidate=new.Kernel(c,None);index=new.PrefixValidationIndex(candidate)
 config={'process_noise':.02,'ci_weight':.5,'birth_score':.1,'prune_score':.01,'survival_per_second':.99,'max_age_us':10000000}
 numerical=0
 for handle in range(1,h+1):
  groups,labels=baseline.groups(handle);want=groups[labels[-1]];got=index.history(handle);assert got==want
  a=old.fresh_history(want,config);b=new.fresh_history(got,config)
  for key in a:
   if isinstance(a[key],np.ndarray):assert a[key].tobytes()==b[key].tobytes()
   else:assert a[key]==b[key]
  numerical+=1
 for handle in handles[n]:
  a=baseline.outputs(handle,5000000,config,'fixture',6000000);b=candidate.outputs(handle,5000000,config,'fixture',6000000)
  assert len(a)==len(b)
  for x,y in zip(a,b):
   for key in x:
    if isinstance(x[key],np.ndarray):assert x[key].tobytes()==y[key].tobytes()
    else:assert x[key]==y[key]
 # Each corruption lies on a complete target path so both validators must reject.
 target=handles[n][0];record=c.execute('SELECT * FROM prefixes WHERE h=?',(target,)).fetchone();corruptions={
  'wrong_root':('UPDATE prefixes SET root=999 WHERE h=?',(target,)),
  'wrong_previous':('UPDATE prefixes SET previous_root=999 WHERE h=?',(target,)),
  'wrong_depth':('UPDATE prefixes SET depth=999 WHERE h=?',(target,)),
  'illegal_choice':('UPDATE prefixes SET choice=999 WHERE h=?',(target,)),
  'cycle':('UPDATE prefixes SET parent=h WHERE h=?',(target,)),
  'missing_parent':('UPDATE prefixes SET parent=99999 WHERE h=?',(target,)),
  'unsupported_choice':('DELETE FROM potentials WHERE i=? AND p=?',(n-1,record[3])),
 }
 for name,(sql,args) in corruptions.items():
  c.execute('SAVEPOINT bad');c.execute(sql,args)
  for mode in ('baseline','candidate'):
   try:
    if mode=='baseline':old.Kernel(c,None).groups(target)
    else:new.PrefixValidationIndex(new.Kernel(c,None))
   except (AssertionError,KeyError,IndexError):pass
   else:raise AssertionError(('accepted corruption',name,mode))
  c.execute('ROLLBACK TO bad');c.execute('RELEASE bad')
 result={'at':datetime.datetime.now().astimezone().isoformat(),'branching_prefixes':h,'identity_histories_exact':h,'fresh_recomputations_byte_exact':numerical,'outputs_byte_exact':len(handles[n]),'malformed_rejected_by_both':list(corruptions),'packed_array_bytes':index.packed_bytes(),'scope':'software branching fixtures only; full sequence qualification not performed','deployed':False}
 out=P/'software-equivalence-result.json';assert not out.exists();out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
