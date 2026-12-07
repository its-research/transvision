from pathlib import Path
# Reuse only frozen class/method extraction, not synthetic benchmark execution.
exec(Path('benchmark_incremental_projection.py').read_text().split('results=[]')[0])
src=sqlite3.connect('file:/baseline/baseline.sqlite?mode=ro',uri=True,timeout=5)
src.execute('BEGIN')
state=json.loads(src.execute("SELECT v FROM pc86_meta WHERE k='state'").fetchone()[0])
payload=json.loads(src.execute("SELECT v FROM pc86_meta WHERE k='recovery_off_restriction'").fetchone()[0])
rows=[];h=state['output']
while True:
 row=src.execute('SELECT * FROM pc86_prefixes WHERE h=?',(h,)).fetchone()
 assert row is not None;rows.append(row)
 if not h:break
 h=row[1]
rows.reverse();src.close()
rows=[tuple(v.decode() if isinstance(v,bytes) else v for v in row) for row in rows]
assert all(r[2]==i for i,r in enumerate(rows))
fixture={'component':86,'state':state,'restriction':payload,'prefixes':rows}
raw=json.dumps(fixture,sort_keys=True).encode();Path('/output/real-history-fixture.json').write_bytes(raw)
ids=[r[0] for r in rows];depths=set(sorted(i for indices,_ in payload['clauses'] for i in indices)[-8:]);reference=[];candidate=[];results=[]
for name,fn in [('frozen',ns['HistoryRestriction'].kernel_choice),('incremental',projected_kernel_choice)]:
 k=K();k.cache=OrderedDict();k.config=types.SimpleNamespace(prefix_cache_entries=16);k.db=sqlite3.connect(':memory:')
 k.db.execute('CREATE TABLE prefixes(h INTEGER PRIMARY KEY,parent,depth,choice,root,previous_root,jumps,sha)')
 k.db.executemany('INSERT INTO prefixes VALUES(?,?,?,?,?,?,?,?)',rows);k.db.commit()
 r=ns['HistoryRestriction'](payload['clauses']);q=[0]
 def trace(sql):
  if sql.startswith('SELECT'):q[0]+=1
 k.db.set_trace_callback(trace);start=time.perf_counter();answers=[]
 # Incremental traverses the entire real output path. Frozen checks the final 8 depths.
 for d,h in enumerate(ids[:-1]):
  roots=(0,d//2,rows[d+1][4]) if d in depths else (rows[d+1][4],)
  if name=='frozen' and d not in depths:continue
  for root in roots:
   value=fn(r,k,h,root)
   if d in depths:answers.append((d,root,value))
 elapsed=time.perf_counter()-start
 if name=='frozen':reference=answers
 else:candidate=answers
 results.append(dict(arm=name,wall_seconds=elapsed,selects=q[0],depths_checked=len(depths) if name=='frozen' else len(ids)-1,compared_choices=len(answers)))
 print(json.dumps(results[-1]),flush=True);k.db.close()
assert candidate==reference
result=dict(passed=True,fixture_sha256=hashlib.sha256(raw).hexdigest(),component=86,path_depth=len(ids)-1,clauses=[(len(a),len(b)) for a,b in payload['clauses']],results=results,scope='real baseline component86 output path; final8-restricted-depth restriction parity; not complete event313 replay or end-to-end speedup')
Path('/output/real-history-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
