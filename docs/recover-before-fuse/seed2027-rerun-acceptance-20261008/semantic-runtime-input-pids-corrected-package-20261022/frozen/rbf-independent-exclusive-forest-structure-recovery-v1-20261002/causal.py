"""Read-only raw bytes, factor digests and arrival admission for every commit."""
import hashlib,json,math,sqlite3
from pathlib import Path
from oracle import canonical,digest,sha

def verify_database(path,expected_sha):
 path=Path(path);assert sha(path)==expected_sha
 db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
 try:
  meta={k:json.loads(v) for k,v in db.execute('SELECT k,v FROM meta')};sequence=meta['sequence_id'];rows=[];maximum=[];last=-1
  for i,node,source,frame,index,state,arrival,score,raw,h in db.execute('SELECT * FROM observations ORDER BY i'):
   assert i==len(rows) and hashlib.sha256(raw).hexdigest()==h
   r=json.loads(raw);n=r['node'];assert r['sequence_id']==sequence and n['node_id']==node and n['source_id']==source and n['frame_id']==frame
   assert r['detection_index']==index and r['state_us']==state and n['arrival_us']==arrival and r['score']==score
   assert 0<=n['information_us']<=arrival and 0<=state<=arrival and arrival>=last and math.isfinite(score)
   assert len(r['features'])==203 and all(math.isfinite(v) for v in r['features'])
   pots=list(db.execute('SELECT p,w FROM potentials WHERE i=? ORDER BY p',(i,)))
   assert pots and pots[0][0]==-1 and len(pots)==len(dict(pots)) and all(-1<=p<i and math.isfinite(w) for p,w in pots)
   rows.append(dict(raw=r,sha256=h,factors=pots,state_us=state,arrival_us=arrival));last=arrival;maximum.append(max(maximum[-1] if maximum else 0,arrival))
  h=hashlib.sha256();previous=0;previous_clock=-1;previous_reference=-1;events=0
  for ordinal,event_id,pb,ab in db.execute('SELECT ordinal,event_id,prediction,audit FROM events ORDER BY ordinal'):
   p,a=json.loads(pb),json.loads(ab);n=a['observation_count'];clock=p['decision_timestamp_us'];reference=p['box_reference_timestamp_us']
   assert ordinal==events and event_id==a['event_id'] and 0<=reference<=clock and reference>previous_reference and clock>=previous_clock
   assert previous<=n<=len(rows) and a['new_observations']==n-previous and not a['rescored_rows']
   assert not n or maximum[n-1]<=clock
   new=rows[previous:n];assert all(r['arrival_us']>=previous_clock for r in new)
   assert a['appended_rows']==[[list(x) for x in r['factors']] for r in new]
   for i in range(previous,n):h.update(canonical([i,rows[i]['sha256'],rows[i]['factors']])+b'\n')
   assert h.hexdigest()==a['factor_rows_sha256']
   # Scope is declared explicitly; do not infer extra decision inputs from a
   # schedule or from the presence of nonempty queries.
   indices=a['decision_indices'];assert len(set(indices))==len(indices) and all(type(i) is int and 0<=i<n for i in indices)
   # Flatten SQL one-column rows for an independent local/global index mapping.
   membership={s['component']:[g for g, in db.execute('SELECT global_i FROM component_members WHERE component=? AND local_i<? ORDER BY local_i',(s['component'],s['nodes']))] for s in a['components']}
   for s in a['components']:
    members=membership[s['component']];expected=[i for i,g in enumerate(members) if g in indices]
    assert s['decision_indices']==expected and s['indices_count']==len(expected)
   previous=n;previous_clock=clock;previous_reference=reference;events+=1
  assert previous==len(rows) and events==meta['state']['events'] and sha(path)==expected_sha
  return dict(kind='rbf_independent_raw_factor_and_event_causal_binding',events=events,observations=len(rows),raw_observation_bytes_and_scalar_columns_verified=True,all_cumulative_raw_factor_commit_digests_verified=True,all_admitted_information_and_arrivals_before_decision=True,no_old_factor_rescore=True,all_203_feature_finiteness_only=True,all_203_feature_recipe_values_independently_verified=False)
 finally:db.close()
