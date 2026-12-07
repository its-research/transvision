"""Read-only reference cache sizing; never replay or allocate CUDA."""
import ast,hashlib,json,os,resource,sqlite3,sys,tarfile,datetime
from pathlib import Path
from dataclasses import dataclass

def heap(obj):
 pending=[obj];seen=set();total=0
 while pending:
  x=pending.pop()
  if id(x) in seen:continue
  seen.add(id(x));total+=sys.getsizeof(x)
  if isinstance(x,dict):pending.extend(x.keys());pending.extend(x.values())
  elif isinstance(x,(tuple,list)):pending.extend(x)
  if hasattr(x,'__dict__'):pending.append(vars(x))
 return total

def main():
 assert sys.version_info[:2]==(3,12) and os.environ.get('CUDA_VISIBLE_DEVICES')==''
 resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3));os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 root=Path('/home/lbin/rbf-branch-state-authorized-20261021')
 b=(root/'manifest').read_bytes();assert hashlib.sha256(b).hexdigest()=='ce8bf75c2b1c29aba37088aac6f286487097d8026a32ce3a5d718cc1d1313213'
 m=json.loads(b);name='execution/transvision/models/event_track_v2x/persistent_forest.py'
 with tarfile.open(root/'inputs','r:gz') as t:b=t.extractfile(name).read()
 assert m['files'][name]==dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 nodes=[n for n in ast.parse(b).body if isinstance(n,ast.ClassDef) and n.name=='_Prefix'];assert len(nodes)==1
 ns={'dataclass':dataclass};exec(compile(ast.Module(body=nodes,type_ignores=[]),name,'exec'),ns)
 dbpath=root/'capacity-readonly/reference.sqlite';h=hashlib.sha256()
 with dbpath.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 assert h.hexdigest()=='c6fd79ebe28ba06050c68b2fc1694b55b516e59dfe4926e47468820496f22b80'
 db=sqlite3.connect('file:'+str(dbpath)+'?mode=ro&immutable=1',uri=True)
 tables=[r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'") if r[0]=='prefixes' or (r[0].startswith('pc') and r[0].endswith('_prefixes') and r[0][2:-9].isdigit())]
 count=maximum=0
 for table in tables:
  for r in db.execute('SELECT * FROM "'+table+'"'):
   obj=ns['_Prefix'](*r[:6],tuple(json.loads(r[6])),r[7]);maximum=max(maximum,heap(obj));count+=1
 assert count>0
 rowmax=0
 for i, in db.execute('SELECT DISTINCT i FROM potentials'):
  rowmax=max(rowmax,heap(tuple(db.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p',(i,)))))
 print(json.dumps(dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),prefix_rows=count,prefix_tables=tables,max_reference_prefix_heap_bytes=maximum,max_reference_potential_row_heap_bytes=rowmax,shared8192_value_sum_bytes=8192*max(maximum,rowmax),scope='Reference values only; excludes keys containers allocator runtime and candidate differences',workload_resource_admitted=False,scientific_acceptance=False)))
if __name__=='__main__':main()
