"""Focused rejection of cross-branch metadata and duplicate source frames."""
import importlib.util,sqlite3,json,datetime
from pathlib import Path
P=Path(__file__).resolve().parent

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('baseline',P.parent/'V2V-fresh-state-query-cache-candidate-20261027/oracle_query_cache_candidate.py');new=load('candidate',P/'oracle_prefix_structure_candidate.py')
c=sqlite3.connect(':memory:');c.executescript('CREATE TABLE observations(i INTEGER PRIMARY KEY,raw TEXT);CREATE TABLE prefixes(h INTEGER PRIMARY KEY,parent INTEGER,depth INTEGER,choice INTEGER,root INTEGER,previous_root INTEGER);CREATE TABLE potentials(i INTEGER,p INTEGER);')
for i in range(3):
 row={'node':{'source_id':0,'frame_id':str(i),'node_id':str(i)}};c.execute('INSERT INTO observations VALUES(?,?)',(i,json.dumps(row)));c.executemany('INSERT INTO potentials VALUES(?,?)',[(i,j) for j in range(-1,i)])
c.executemany('INSERT INTO prefixes VALUES(?,?,?,?,?,?)',[(0,None,0,None,None,None),(1,0,1,-1,0,None),(2,1,2,-1,1,None),(3,1,2,0,0,1),(4,2,3,1,1,2)])
k=old.Kernel(c,None);groups,labels=k.groups(4);idx=new.PrefixValidationIndex(new.Kernel(c,None));assert idx.history(4)==groups[labels[-1]]
tests=[('cross_branch_previous','UPDATE prefixes SET previous_root=3 WHERE h=4',()),('duplicate_source_frame','UPDATE observations SET raw=? WHERE i=2',(json.dumps({'node':{'source_id':0,'frame_id':'1','node_id':'2'}}),)),('missing_original_observation','DELETE FROM observations WHERE i=1',())]
for name,sql,args in tests:
 c.execute('SAVEPOINT bad');c.execute(sql,args)
 for mode in ('original','candidate'):
  try:
   if mode=='original':old.Kernel(c,None).groups(4)
   else:new.PrefixValidationIndex(new.Kernel(c,None))
  except (AssertionError,KeyError):pass
  else:raise AssertionError(('unexpectedly accepted',name,mode))
 c.execute('ROLLBACK TO bad');c.execute('RELEASE bad')
r={'at':datetime.datetime.now().astimezone().isoformat(),'valid_sibling_branch_history_exact':True,'rejected_by_original_and_candidate':[x[0] for x in tests],'full_sequence_qualification':False};out=P/'cross-branch-and-slot-rejection-result.json';assert not out.exists();out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
