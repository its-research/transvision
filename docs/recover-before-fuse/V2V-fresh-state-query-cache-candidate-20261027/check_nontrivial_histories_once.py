import datetime, hashlib, importlib.util, json, sqlite3, time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
D=BASE/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit3-collected-final-20261027'
def load(name,path,pin):
 b=path.read_bytes();assert hashlib.sha256(b).hexdigest()==pin
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 out=P/'nontrivial-histories-once-result.json';assert not out.exists()
 prep=json.loads((P/'preparation.json').read_text());old=load('old',Path(prep['original_source']),prep['original_sha256']);new=load('candidate',Path(prep['candidate_source']),prep['candidate_sha256'])
 db=D/'complete-unit-0003/replay/sequence-0.sqlite';before=db.stat();seal=json.loads((D/'complete-unit-seal.json').read_text());uri=db.as_uri()+'?mode=ro&immutable=1';connections=[sqlite3.connect(uri,uri=True),sqlite3.connect(uri,uri=True)];config={k:json.loads(v) for k,v in connections[0].execute('SELECT k,v FROM meta')}['config']['state'];cases=[];measurements=[]
 for component in [307,310,317]:
  n=connections[0].execute(f'SELECT count(*) FROM pc{component}_states s JOIN pc{component}_prefixes p ON p.h=s.h WHERE p.choice>=0').fetchone()[0];assert n>0;handles=[]
  for offset in sorted(set([0,n//2,n-1])):
   if offset>=0:
    h=connections[0].execute(f'SELECT s.h FROM pc{component}_states s JOIN pc{component}_prefixes p ON p.h=s.h WHERE p.choice>=0 ORDER BY s.h LIMIT 1 OFFSET ?', (offset,)).fetchone()[0];handles.append(h)
  kernels=[old.Kernel(connections[0],component),new.Kernel(connections[1],component)];results=[[],[]]
  for version,(module,kernel,con) in enumerate(zip([old,new],kernels,connections)):
   count=[0]
   def trace(sql):count[0]+=1
   con.set_trace_callback(trace);start=time.monotonic();cpu=time.process_time()
   for repeat in range(2):
    for handle in handles:results[version].append(kernel.groups(handle))
   measurements.append({'component':component,'version':['original','query_cache'][version],'group_calls':2*len(handles),'SQL_statements':count[0],'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu});con.set_trace_callback(None)
  assert results[0]==results[1]
  for i,(groups,labels) in enumerate(results[0][:len(handles)]):
   rows=groups[labels[-1]];assert len(rows)>=2;a=old.fresh_history(rows,config);b=new.fresh_history(results[1][i][0][labels[-1]],config)
   assert a.keys()==b.keys()
   for k in a:
    if isinstance(a[k],np.ndarray):assert a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes()
    else:assert a[k]==b[k]
   cases.append({'component':component,'handle':handles[i],'full_history_rows':len(rows),'groups_and_labels_exact':True,'fresh_independent_numeric_bytes_exact':True})
  assert len(kernels[1]._prefix_records)<=65536 and len(kernels[1]._potential_membership)<=65536
 for con in connections:con.close()
 after=db.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
 result={'at':datetime.datetime.now().astimezone().isoformat(),'database':str(db),'database_sha256_from_previously_verified_seal':seal['files']['sequence-0.sqlite']['sha256'],'original_sha256':prep['original_sha256'],'candidate_sha256':prep['candidate_sha256'],'cases':cases,'query_measurements':measurements,'scope':'sampled original database histories only; exploratory query cost while other work runs; not full numerical acceptance or formal resource measurement','complete_445762_states_checked':False,'whole_sequence_end_to_end_speedup_proven':False,'tolerance_changed':False,'live_process_replaced':False}
 out.write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
