"""Independent complete-event byte/factor/causality checks; no production imports."""
from pathlib import Path
import json,hashlib,argparse,datetime,math,sqlite3
canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
sha=lambda b:hashlib.sha256(b).hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--readback',type=Path,required=True);args=ap.parse_args();r=args.readback
receipt=json.loads((r/'independent-byte-readback.json').read_bytes());assert receipt['full_archive_and_all94_members_verified']
for name,spec in receipt['metadata']['manifest']['files'].items():
 b=(r/name).read_bytes();assert len(b)==spec['bytes'] and sha(b)==spec['sha256']
contract=json.loads((r/'execution-contract.json').read_bytes());state=contract['configuration']['state'];rows=[]
for case,count in [('physical_path_crossing',84),('geometric_occlusion_reappearance',69)]:
 folder=r/case;inp=json.loads((folder/'input.json').read_bytes());f=json.loads((folder/'factors.json').read_bytes());assert len(inp['observations'])==len(f['rows'])==count
 db=sqlite3.connect((folder/'tracker.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
 assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
 database_events=db.execute('SELECT event_id,prediction,audit FROM events ORDER BY ordinal').fetchall()
 assert len(database_events)==21 and db.execute('SELECT count(*) FROM observations').fetchone()[0]==count
 for index,node_id,source,frame,detection_index,state_us,arrival_us,score,raw,raw_sha in db.execute('SELECT * FROM observations ORDER BY i'):
  o=inp['observations'][index];d=json.loads(raw)
  assert sha(raw if isinstance(raw,bytes) else raw.encode())==raw_sha
  assert (node_id,source,frame,detection_index,state_us,arrival_us,score)==(o['node_id'],o['source_id'],o['frame_id'],index,o['state_us'],o['arrival_us'],o['score'])
  assert d['node']=={key:o[key] for key in ['node_id','source_id','frame_id','information_us','arrival_us']}
  assert d['sequence_id']==case and d['detection_index']==index and d['state_us']==o['state_us']
  assert d['mean']==o['mean'] and d['covariance']==o['covariance'] and d['score']==o['score']
  features=[0.]*203;features[138]=1.;features[200:202]=[.8,.8]
  assert d['features']==features and d['source_cache_sha256']=='a'*64
 stored_factors=db.execute('SELECT i,p,w FROM potentials ORDER BY i,p').fetchall()
 expected_factors=sorted((i,parent,value) for i,row in enumerate(f['rows']) for parent,value in row['choices'])
 assert stored_factors==expected_factors
 previous_prediction=previous_audit='0'*64;seen=0;recoveries=0
 for ordinal,e in enumerate(inp['schedule']):
  p=json.loads((folder/(e['event_id']+'-prediction.json')).read_bytes());a=json.loads((folder/(e['event_id']+'-audit.json')).read_bytes());n=e['available_observations']
  assert p['commit_sha256']==sha(canonical({k:v for k,v in p.items() if k!='commit_sha256'}))
  assert p['previous_commit_sha256']==previous_prediction and a['previous_audit_sha256']==previous_audit
  stored_id,stored_prediction,stored_audit=database_events[ordinal]
  assert stored_id==e['event_id'] and json.loads(stored_prediction)==p and json.loads(stored_audit)==a
  assert a['prediction_sha256']==p['commit_sha256'];previous_prediction=p['commit_sha256'];previous_audit=sha(canonical(a))
  assert p['decision_timestamp_us']==e['decision_us'] and p['box_reference_timestamp_us']==e['reference_us']
  assert p['sequence_id']==a['sequence_id']==case and a['event_id']==e['event_id']
  assert a['observation_count']==n and a['new_observations']==n-seen
  assert a['appended_rows']==[x['choices'] for x in f['rows'][seen:n]]
  assert a['beam_width']==4 and not a['recovery_enabled'] and not a['archived_prefixes_used_for_recovery'] and not a['reproduced_classical_mht']
  for counter,cap in a['work_caps'].items():
   assert cap==contract['configuration']['max_'+counter] and 0<=a[counter]<=cap
  assert a['configuration_sha256']==sha(canonical(contract['configuration']))
  assert not a['learned_allocation_policy'] and not a['true_posterior_or_metric_bound']
  assert all(o['arrival_us']<=e['decision_us'] for o in inp['observations'][:n])
  for component in a['components']:
   assert len(component['active'])<=state['active_limit'];recoveries+=len(component.get('recovery_events',[]))
  for prediction in p['predictions']:
   assert len(prediction['mean'])==9 and len(prediction['covariance'])==9
   assert all(math.isfinite(x) for x in prediction['mean'])
   assert all(len(row)==9 and all(math.isfinite(x) for x in row) for row in prediction['covariance'])
   covariance=prediction['covariance'];lower=[[0.]*9 for _ in range(9)]
   for i in range(9):
    for j in range(9):assert abs(covariance[i][j]-covariance[j][i])<=1e-10+1e-10*abs(covariance[j][i])
    for j in range(i+1):
     residual=covariance[i][j]-math.fsum(lower[i][k]*lower[j][k] for k in range(j))
     if i==j:
      assert residual>0.;lower[i][j]=math.sqrt(residual)
     else:lower[i][j]=residual/lower[j][j]
   assert all(x>0 for x in prediction['mean'][3:6])
  seen=n
 assert seen==count and len(inp['schedule'])==21
 db.close()
 rows.append({'closed_sqlite_integrity_and_all_event_records_verified':True,'case':case,'all_events_verified':21,'all_observations_verified':count,'recovery_event_records':recoveries})
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':sha(Path(__file__).read_bytes()),'rows':rows,'full_event_bytes_factors_and_causal_scope_verified':True,'closed_sqlite_inputs_factors_and_all_event_records_verified':True,'covariance_structure_symmetry_and_positive_definiteness_verified':True,'independent_continuous_state_recomputation_complete':False,'independent_recovery_witness_complete':False,'global_exact_posterior_complete':False,'full_F_acceptance':False}
(r/'independent-full-event-byte-factor-admission.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
