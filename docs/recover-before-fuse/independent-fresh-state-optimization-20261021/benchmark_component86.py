import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,time,hashlib,sqlite3,concurrent.futures,multiprocessing,resource
from pathlib import Path
import candidate as c
import original_oracle as o
ROOT=Path(__file__).resolve().parent
DB=ROOT/'sequence0002.sqlite'
class Uncached(c.CachedDB):
 def execute(self,sql,args=()):
  self.queries+=1
  return self.db.execute(sql,args)
def init(mode):
 c.initialize(DB)
 if mode=='original':
  c._DB=Uncached(c._DB.db);c._KERNELS=lambda component:o.Kernel(c._DB,component)
def work(job):
 component,offset,limit=job;start=time.process_time();queries=c._DB.queries
 k=c._KERNELS(component);h=hashlib.sha256();n=0;err=0.
 for handle,payload in c._DB.db.execute(f'SELECT h,payload FROM {k.prefix}states ORDER BY h LIMIT ? OFFSET ?',(limit,offset)):
  groups,labels=k.groups(handle);assert labels
  expected=o.fresh_history(groups[labels[-1]],c._CONFIG);stored=json.loads(payload)
  for key in ('mean','covariance'):err=max(err,o.close(stored[key],expected[key]))
  for key in ('first_us','last_us','last_order','max_score'):assert stored[key]==expected[key]
  value={key:(v.tolist() if hasattr(v,'tolist') else v) for key,v in expected.items()}
  h.update(json.dumps([handle,value],sort_keys=True,separators=(',',':'),allow_nan=False).encode());n+=1
 return dict(job=job,states=n,max_abs_error=err,recomputed_sha256=h.hexdigest(),cpu_seconds=time.process_time()-start,SQL_queries=c._DB.queries-queries,RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def main():
 digest=hashlib.sha256()
 with DB.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):digest.update(b)
 assert digest.hexdigest()=='f096621a8aa3808f134b9dadafa61f2ae6db474b793ea6583586e20bcccda831'
 with sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True) as db:
  assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
  components=[r[0] for r in db.execute('select component from component_catalog order by component')]
  inventory=[dict(component=x,states=db.execute(f'select count(*) from pc{x}_states').fetchone()[0],max_depth=db.execute(f'select max(depth) from pc{x}_prefixes').fetchone()[0]) for x in components]
 # Deep histories across the largest state component; equal immutable jobs in all modes.
 largest=next(x for x in inventory if x['component']==86);n=largest['states'];size=16
 jobs=[(largest['component'],int(i*(n-size)/15),size) for i in range(16)]
 plan=dict(database_sha256=digest.hexdigest(),inventory=inventory,jobs=jobs,scope='256 states sampled across component86; not full sequence acceptance',atol=o.ATOL,rtol=o.RTOL)
 (ROOT/'benchmark-plan-component86.json').write_text(json.dumps(plan,indent=2));print(json.dumps({'stage':'plan','largest':largest,'jobs':len(jobs)}),flush=True)
 outputs={}
 for mode,workers in [('original',1),('cached',1),('cached',8)]:
  start=time.monotonic()
  with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=init,initargs=(mode,)) as pool:
   rows=list(pool.map(work,jobs,chunksize=1))
  wall=time.monotonic()-start;cpu=sum(r['cpu_seconds'] for r in rows)
  result=dict(mode=mode,workers=workers,wall_seconds=wall,work_cpu_seconds=cpu,effective_cores=cpu/wall,rows=rows,SQL_queries=sum(r['SQL_queries'] for r in rows))
  key=f'{mode}-{workers}';outputs[key]=result;(ROOT/f'{key}-component86.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
 ref=[(r['job'],r['states'],r['max_abs_error'],r['recomputed_sha256']) for r in outputs['original-1']['rows']]
 for result in outputs.values():assert [(r['job'],r['states'],r['max_abs_error'],r['recomputed_sha256']) for r in result['rows']]==ref
 (ROOT/'benchmark-result-component86.json').write_text(json.dumps(dict(plan=plan,results=outputs,exact_recomputed_state_parity=True,full_sequence_acceptance=False),indent=2))
if __name__=='__main__':main()
