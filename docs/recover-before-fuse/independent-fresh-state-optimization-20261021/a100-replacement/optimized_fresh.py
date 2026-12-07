"""Independent arithmetic unchanged; cache immutable SQL rows, parallelize states."""
import ast,hashlib,json,sqlite3,time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import original_oracle as original
SOURCE=Path(original.__file__).read_bytes()
assert hashlib.sha256(SOURCE).hexdigest()=='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
class One:
 def __init__(self,row):self.row=row
 def fetchone(self):return self.row
class CachedDB:
 def __init__(self,db):
  self.db=db;self.queries=0
  self.lookup=lru_cache(maxsize=32768)(self._lookup)
 def _lookup(self,sql,args):
  self.queries+=1
  return self.db.execute(sql,args).fetchone()
 def execute(self,sql,args=()):
  if sql.startswith('SELECT h,parent,depth,choice,root,previous_root FROM ') or sql.startswith('SELECT 1 FROM '):
   return One(self.lookup(sql,tuple(args)))
  return self.db.execute(sql,args)
_DB=None
_KERNELS=None
_CONFIG=None
def initialize(path):
 global _DB,_KERNELS,_CONFIG
 _DB=CachedDB(sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True))
 _KERNELS=lru_cache(maxsize=4)(lambda c:original.Kernel(_DB,c))
 _CONFIG=json.loads(_DB.db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])['state']
def check_chunk(job):
 component,offset,limit=job;k=_KERNELS(component);n=0;err=0.;start=time.process_time()
 for handle,payload in _DB.db.execute(f'SELECT h,payload FROM {k.prefix}states ORDER BY h LIMIT ? OFFSET ?',(limit,offset)):
  groups,labels=k.groups(handle);assert labels
  expected=original.fresh_history(groups[labels[-1]],_CONFIG);stored=json.loads(payload)
  for key in ('mean','covariance'):err=max(err,original.close(stored[key],expected[key]))
  for key in ('first_us','last_us','last_order','max_score'):assert stored[key]==expected[key]
  n+=1
 return dict(states=n,max_abs_error=err,cpu=time.process_time()-start,cache=_DB.lookup.cache_info()._asdict())
def verify_database(path,expected_sha256,progress=lambda x:None,workers=8):
 digest=hashlib.sha256()
 with Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
 assert digest.hexdigest()==expected_sha256
 with sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True) as db:
  assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
  catalog=db.execute("SELECT 1 FROM sqlite_master WHERE name='component_catalog'").fetchone()
  cs=[r[0] for r in db.execute('SELECT component FROM component_catalog ORDER BY component')] if catalog else [None]
  jobs=[]
  for c in cs:
   prefix='' if c is None else f'pc{c}_'
   n=db.execute(f'SELECT count(*) FROM {prefix}states').fetchone()[0]
   jobs.extend((c,o,min(256,n-o)) for o in range(0,n,256))
 with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(path),)) as pool:
  results=[];completed=0;started=time.monotonic()
  for value in pool.map(check_chunk,jobs,chunksize=1):
   results.append(value);completed+=value['states']
   progress(dict(states=completed,events=0))
   print(json.dumps(dict(stage='optimized_fresh_chunk',states=completed,total_states=sum(j[2] for j in jobs),workers=workers,wall_seconds=time.monotonic()-started,cpu_seconds=sum(r['cpu'] for r in results))),flush=True)
 # Reuse the exact original output verification; replace only the state-phase loop.
 tree=ast.parse(SOURCE);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_database')
 tr=next(n for n in fn.body if isinstance(n,ast.Try))
 idx=next(i for i,n in enumerate(tr.body) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='component')
 tr.body[idx:idx+1]=ast.parse("counts['states']=STATE_COUNT\ncounts['max_abs_error']=STATE_ERROR").body
 ns=dict(vars(original));ns.update(STATE_COUNT=sum(r['states'] for r in results),STATE_ERROR=max((r['max_abs_error'] for r in results),default=0.))
 code=ast.Module(body=[fn],type_ignores=[]);ast.fix_missing_locations(code);exec(compile(code,'original_output_phase','exec'),ns)
 return ns['verify_database'](path,expected_sha256,progress)
