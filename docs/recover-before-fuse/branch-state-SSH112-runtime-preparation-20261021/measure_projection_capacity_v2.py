"""Read-only metadata sizing; no prediction, state or numeric recomputation."""
import hashlib,json,sqlite3,sys,re,datetime,resource
from pathlib import Path
from measure_input_capacity import heap_size,sha
ROOT=Path('/home/lbin/rbf-branch-state-authorized-20261021/capacity-readonly')
dbfile=ROOT/'reference.sqlite'
assert sys.version_info[:2]==(3,12)
assert sha(dbfile)=='c6fd79ebe28ba06050c68b2fc1694b55b516e59dfe4926e47468820496f22b80'
db=sqlite3.connect(dbfile.as_uri()+'?mode=ro',uri=True)
components=[]
for name, in db.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')"):
 m=re.fullmatch(r'pc(\d+)_observations',name)
 if not m:continue
 c=int(m[1]);rows={i:json.loads(raw) for i,raw in db.execute(f'SELECT i,raw FROM pc{c}_observations')}
 row_heap=heap_size(rows);n=len(rows);del rows
 prefixes={r[0]:r for r in db.execute(f'SELECT h,parent,depth,choice,root,previous_root,sha FROM pc{c}_prefixes')}
 prefix_heap=heap_size(prefixes);np=len(prefixes);del prefixes
 components.append(dict(component=c,observations=n,prefixes=np,decoded_rows_heap_bytes=row_heap,prefix_dictionary_heap_bytes=prefix_heap,total_heap_bytes=row_heap+prefix_heap))
assert components, 'component observation views missing'
seq=json.loads(db.execute("SELECT v FROM meta WHERE k='sequence_id'").fetchone()[0]);event_bounds=[]
for ordinal,a in db.execute('SELECT ordinal,audit FROM events ORDER BY ordinal'):
 a=json.loads(a);event_bounds.append(dict(ordinal=ordinal,prediction_upper_bound=sum(len(c['branches'])*c['nodes'] for c in a['components']),branches=sum(len(c['branches']) for c in a['components'])))
# Finite float64 decimal representation: reserve 32 bytes/value including delimiter.
# Prediction: mean[9], covariance[9][9], score, fixed keys/labels and escaped ID.
per_prediction=91*32+512+6*(len(seq)+25)
witness_bound=sum(e['prediction_upper_bound']*per_prediction+e['branches']*128+1024 for e in event_bounds)
result=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=sha(Path(__file__)),database_sha256=sha(dbfile),components=components,
 cache_33_component_heap_upper_bound=sum(sorted((c['total_heap_bytes'] for c in components),reverse=True)[:33]),
 projection_cache_limit=32,transient_components_before_eviction=33,
 maximum_event_branch_prediction_upper_bound=max(e['prediction_upper_bound'] for e in event_bounds),
 finite_prediction_JSON_byte_upper_bound=per_prediction,witness_JSONL_byte_upper_bound=witness_bound,
 maximum_event_witness_JSON_bytes=max(e['prediction_upper_bound']*per_prediction+e['branches']*128+1024 for e in event_bounds),
 inspector_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
 workload_resource_admitted=False,independent_numeric_acceptance=False)
db.close()
with (ROOT/'projection-capacity-v2.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in result.items() if k!='components'}),flush=True)
