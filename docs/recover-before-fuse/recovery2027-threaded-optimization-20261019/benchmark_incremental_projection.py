import ast, json, sqlite3, time, types, hashlib
from pathlib import Path
from dataclasses import dataclass
from collections import OrderedDict
from incremental_projection_candidate import projected_kernel_choice
from kernel_projection_candidate import projected_kernel_choice as previous
R=Path('/runtime/transvision/models/event_track_v2x')
ns={'dataclass':dataclass,'json':json}
a=ast.parse((R/'recovery_off_tracking.py').read_bytes())
c=next(x for x in a.body if isinstance(x,ast.ClassDef) and x.name=='HistoryRestriction')
exec(compile(ast.Module(body=[c],type_ignores=[]),'frozen_restriction','exec'),ns)
a=ast.parse((R/'persistent_forest.py').read_bytes())
p=next(x for x in a.body if isinstance(x,ast.ClassDef) and x.name=='_Prefix')
c=next(x for x in a.body if isinstance(x,ast.ClassDef) and x.name=='PersistentForestTracker')
m=[x for x in c.body if isinstance(x,ast.FunctionDef) and x.name in ('_prefix','ancestor')]
exec(compile(ast.Module(body=[p,*m],type_ignores=[]),'frozen_sql','exec'),ns)
K=type('K',(),{n:ns[n] for n in ('_prefix','ancestor')})
results=[]
for name,fn in [('frozen',ns['HistoryRestriction'].kernel_choice),('previous_projection',previous),('incremental',projected_kernel_choice)]:
 k=K();k.cache=OrderedDict();k.config=types.SimpleNamespace(prefix_cache_entries=16);k.db=sqlite3.connect(':memory:')
 k.db.execute('CREATE TABLE prefixes(h INTEGER PRIMARY KEY,parent,depth,choice,root,previous_root,jumps,sha)')
 n=320
 for d in range(n+1):
  k.db.execute('INSERT INTO prefixes VALUES(?,?,?,?,?,?,?,?)',(d,d-1 if d else None,d,-1,d-1,None,json.dumps([d-(1<<b) for b in range(d.bit_length())]),'fixture'))
 k.db.commit();before=hashlib.sha256(k.db.serialize()).hexdigest();queries=[0]
 def trace(sql):
  if sql.startswith('SELECT'):queries[0]+=1
 k.db.set_trace_callback(trace)
 ids=tuple(range(n));r=ns['HistoryRestriction']([(ids,(ids,(0,)*n))]);answers=[]
 start=time.perf_counter();cpu=time.process_time()
 for d in range(n):
  for root in (0,d//2,d):answers.append(fn(r,k,d,root))
 result=dict(arm=name,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu,selects=queries[0],calls=len(answers),answer_sha256=hashlib.sha256(bytes(answers)).hexdigest(),database_unchanged=before==hashlib.sha256(k.db.serialize()).hexdigest(),cache_entries=len(k.cache))
 results.append(result);k.db.close();print(json.dumps(result),flush=True)
assert len({r['answer_sha256'] for r in results})==1
assert all(r['database_unchanged'] and r['cache_entries']<=16 for r in results)
Path('/output/projection-benchmark.json').write_text(json.dumps(dict(passed=True,scope='synthetic 320-prefix SQLite chain, not real event313 speedup',results=results),indent=2))
