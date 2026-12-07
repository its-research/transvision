import ast,json,math,time,os
from pathlib import Path
from dataclasses import dataclass
from measure_thread_scaling import measure
from prepared_threaded_factors_v2_candidate import PreparedThreadedFactors, METRICS
ns=dict(dataclass=dataclass,math=math)
R=Path('/runtime/transvision/models/event_track_v2x')
for filename,names in [('identity_forest.py',{'IdentityNode','ForestFactors'}),('recovery_off_tracking.py',{'HistoryRestriction','RestrictedFactors'})]:
 nodes=[n for n in ast.parse((R/filename).read_text()).body if isinstance(n,ast.ClassDef) and n.name in names]
 exec(compile(ast.Module(body=nodes,type_ignores=[]),filename,'exec'),ns)
f=json.loads(Path('/output/real-history-fixture.json').read_text());rows=f['prefixes'];clauses=f['restriction']['clauses']
depth=max(i for indices,_ in clauses for i in indices)
prefix=tuple(r[3] for r in rows[1:depth+1])
# Controlled candidate fanout; this is not the real event's factor graph.
parents=tuple(sorted({-1,rows[depth+1][3],*range(0,depth,max(1,depth//128))}))
nodes=tuple(ns['IdentityNode'](str(i),0,i,i,str(i)) for i in range(depth+1))
factors=ns['ForestFactors'](nodes,tuple(tuple((p,0.) for p in sorted({-1,prefix[i]})) for i in range(depth))+(tuple((p,0.) for p in parents),))
original=ns['RestrictedFactors'](factors,ns['HistoryRestriction'](clauses))
result=measure(original,prefix,'/output/native.so',provenance={'kind':'real component86 history and prefix with controlled candidate fanout and no collision fixture','not_full_event':True},threads=(1,2,4,8),repeats=3,factory=PreparedThreadedFactors)
result['stage_metrics']=METRICS
result['allowed_CPUs']=sorted(os.sched_getaffinity(0));result['candidate_parents']=len(parents)
Path('/output/prepared-v2-multicore-scaling.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k not in ('samples','baseline_samples')}))
for t in (1,2,4,8):
 v=[s for s in result['samples'] if s['threads']==t];print(json.dumps({'threads':t,'native_workers':max(s['observed_native_workers'] for s in v),'call_CPU_wall_ratios':[s['process_CPU_seconds']/s['wall_seconds'] for s in v]}))
