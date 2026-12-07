"""Real archived seed3407 action inputs; not full replay qualification."""
import ast, dataclasses, hashlib, heapq, json, math, pathlib, sqlite3, sys, time
HERE=pathlib.Path(__file__).resolve().parent
SOURCE=HERE.parent/'teacher-compact-storage-20261014/recovery2027-frozen-source-inspection-20261015/transvision/models/event_track_v2x'
sys.path.insert(0,str(HERE.parents[2]/'tools/event_track_v2x'))
from recovery_off_structure_oracle import replay_contexts
from threaded_factors import ThreadedRestrictedFactors
ns=dict(dataclass=dataclasses.dataclass,math=math,heapq=heapq)
for file,names in [('identity_forest.py',['IdentityNode','ForestFactors']),('recovery_off_tracking.py',['HistoryRestriction','RestrictedFactors']),('paper_decision.py',['conditional_action'])]:
 tree=ast.parse((SOURCE/file).read_text());selected=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
 assert len(selected)==len(names)
 exec(compile(ast.Module(body=selected,type_ignores=[]),file,'exec'),ns)
Node,Factors,Restriction,Restricted,search=[ns[k] for k in ('IdentityNode','ForestFactors','HistoryRestriction','RestrictedFactors','conditional_action')]
p=pathlib.Path('/private/tmp/rbf-threaded-real-3407.sqlite'); expected='909cb3e233b13136e4699786801bdb33808f28801b00a3941e7e6d5be1f7cd7b'
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
db=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
raw={i:json.loads(v)['node'] for i,v in db.execute('select i,raw from observations')}
meta={k:json.loads(v) for k,v in db.execute('select k,v from meta')}
class Traced:
 def __init__(self,f): self.f=f;self.nodes=f.nodes;self.trace=[]
 def roots(self,p): return self.f.roots(p)
 def children(self,p):
  v=self.f.children(p);self.trace.append((p,v));return v
checks=events=expansions=skipped=0;start=time.monotonic()
for ordinal,pred,audit,contexts in replay_contexts(db):
 remaining=meta['config']['state']['paper_action_budget']
 for ctx in contexts:
  s=ctx.summary;n=s['nodes']
  if not s['active'] or n>meta['config']['max_decision_nodes']:
   skipped+=1;continue
  nodes=tuple(Node(**raw[g]) for g in ctx.members[:n]);rows=tuple(tuple(r) for r in ctx.tree.factors[:n])
  f=Restricted(Factors(nodes,rows),Restriction(ctx.clauses))
  def path(h):
   v=[]
   while h:
    r=ctx.tree.p[h];v.append(r[3]);h=r[1]
   return tuple(reversed(v))
  active=tuple(path(r['handle']) for r in s['active']);weights=tuple(r['log_weight'] for r in s['active'])
  left=Traced(f);args=dict(budget=remaining,frontier_limit=meta['config']['state']['paper_action_frontier'])
  baseline=search(left,active,weights,tuple(s['decision_indices']),**args)
  for threads in (1,2,4):
   right=Traced(ThreadedRestrictedFactors(f,'/private/tmp/rbf-restricted-children.dylib',threads))
   assert search(right,active,weights,tuple(s['decision_indices']),**args)==baseline
   assert left.trace==right.trace
   for prefix in active:
    assert ctx.allowed(f.roots(prefix))
    # Exercise real historical legality even when the action lower bound terminates at root.
    for depth in sorted({0,len(prefix)//2,max(0,len(prefix)-1)}):
     assert f.children(prefix[:depth])==right.f.children(prefix[:depth]);checks+=1
   checks+=1
  remaining-=baseline[1]['action_search_steps'];expansions+=len(left.trace)
 events+=1
 print(json.dumps(dict(events=events,checks=checks,elapsed_seconds=time.monotonic()-start,ETA_seconds=None,ETA_reason='heterogeneous components')),flush=True)
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
result=dict(passed=True,seed=3407,events=events,checks=checks,expansions=expansions,capacity_or_empty_skipped=skipped,database_sha256=expected,full_replay_qualified=False,seed2027_hotspot_qualified=False,elapsed_seconds=time.monotonic()-start)
(HERE/'real-prefix-validation.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
