"""Independent raw-chain NumPy float64 reconstruction; no production imports."""
from pathlib import Path
import sqlite3,json,hashlib,math,datetime
import numpy as np
R=Path(__file__).resolve().parent/'full-readback-f1f4c1ede3264cc0834e0e14bb5fb844'
canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
sha=lambda x:hashlib.sha256(x).hexdigest()
assert json.loads((R/'independent-full-event-byte-factor-admission.json').read_bytes())['closed_sqlite_inputs_factors_and_all_event_records_verified']
for name,spec in json.loads((R/'independent-byte-readback.json').read_bytes())['metadata']['manifest']['files'].items():
 b=(R/name).read_bytes();assert len(b)==spec['bytes'] and sha(b)==spec['sha256']
cfg=json.loads((R/'execution-contract.json').read_bytes())['configuration']['state']
wrap=lambda a:(a+math.pi)%(2*math.pi)-math.pi
def transport(m,p,dt):
 f=np.eye(9);f[0,7]=f[1,8]=dt
 return f@m,f@p@f.T+np.eye(9)*cfg['process_noise']*abs(dt)
def fuse(m,p,n,q):
 n=n.copy();n[6]=m[6]+wrap(n[6]-m[6]);w=cfg['ci_weight']
 ip=np.linalg.inv(p);iq=np.linalg.inv(q)
 c=np.linalg.inv(w*ip+(1-w)*iq);v=c@(w*ip@m+(1-w)*iq@n)
 v[6]=wrap(v[6]);return v,(c+c.T)/2
reports=[]
branch_hash_checks=[]
stored_state_checks=[]
stored_branch_hash_checks=[]
for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
 folder=R/case;db=sqlite3.connect((folder/'tracker.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
 nodes={i:json.loads(raw) for i,raw in db.execute('SELECT i,raw FROM observations')}
 observed=0;max_mean=max_cov=max_score=0.;branch_checks=0
 for t in range(0,2000001,100000):
  audit=json.loads((folder/(str(t)+'-audit.json')).read_bytes());pred=json.loads((folder/(str(t)+'-prediction.json')).read_bytes());expected=[]
  for comp in audit['components']:
   component=comp['component'];assert type(component) is int and component>0
   table=f'pc{component}_prefixes'
   prefixes={h:(parent,depth,choice,root,previous) for h,parent,depth,choice,root,previous in db.execute(f'SELECT h,parent,depth,choice,root,previous_root FROM {table}')}
   mapping=dict(db.execute('SELECT local_i,global_i FROM component_members WHERE component=?',(component,)))
   for branch in comp['branches']:
    handle=branch['handle'];latest={};cursor=handle;visited=set()
    while cursor:
     assert cursor not in visited;visited.add(cursor)
     parent,depth,choice,root,previous=prefixes[cursor];latest.setdefault(root,cursor);cursor=parent
    values=[];stored_values=[]
    if not comp['expired_output_only']:
     for root,h in sorted(latest.items()):
      raw_chain=[];cursor=h;visited=set()
      while cursor is not None:
       assert cursor not in visited;visited.add(cursor)
       parent,depth,choice,r,previous=prefixes[cursor]
       assert depth>0 and r==root
       raw_chain.append(nodes[mapping[depth-1]]);cursor=previous
      raw_chain.sort(key=lambda o:(o['state_us'],o['node']['source_id'],o['node']['node_id']))
      assert all(o['node']['arrival_us']<=pred['decision_timestamp_us'] for o in raw_chain)
      m=p=None;last=None
      for o in raw_chain:
       n=np.asarray(o['mean'],dtype=np.float64);q=np.asarray(o['covariance'],dtype=np.float64)
       if m is None:m,p=n,q
       else:m,p=transport(m,p,(o['state_us']-last)/1e6);m,p=fuse(m,p,n,q)
       last=o['state_us']
      stored_row=db.execute(f'SELECT payload FROM pc{component}_states WHERE h=?',(h,)).fetchone()
      assert stored_row is not None
      stored=json.loads(stored_row[0]);mean_error=float(np.max(np.abs(np.asarray(stored['mean'])-m)));cov_error=float(np.max(np.abs(np.asarray(stored['covariance'])-p)))
      assert np.allclose(stored['mean'],m,atol=1e-4,rtol=1e-4) and np.allclose(stored['covariance'],p,atol=1e-4,rtol=1e-4)
      assert stored['last_us']==last and stored['first_us']==min(o['state_us'] for o in raw_chain)
      assert stored['max_score']==max(o['score'] for o in raw_chain)
      stored_state_checks.append({'mean_error':mean_error,'covariance_error':cov_error})
      score=max(o['score']*cfg['survival_per_second']**(max(0,t-o['state_us'])/1e6) for o in raw_chain)
      if max(o['score'] for o in raw_chain)<cfg['birth_score'] or score<cfg['prune_score'] or max(0,t-last)>cfg['max_age_us']:continue
      m,p=transport(m,p,(t-last)/1e6)
      root_node=nodes[mapping[root]]['node']['node_id'];track=case+':'+sha(canonical(['forest-birth',root_node]))[:24]
      sm,sp=transport(np.asarray(stored['mean']),np.asarray(stored['covariance']),(t-stored['last_us'])/1e6)
      stored_values.append({'track_id':track,'class_label':'car','mean':sm.tolist(),'covariance':sp.tolist(),'score':score})
      values.append({'track_id':track,'class_label':'car','mean':m.tolist(),'covariance':p.tolist(),'score':score})
    # Hash equality would require identical floating operation order; numerical comparison uses frozen tolerance.
    stored_branch_hash_checks.append(sha(canonical(stored_values))==branch['state_sha256'])
    branch_hash_checks.append({'case':case,'event_id':str(t),'component':component,'handle':handle,'expected_hash':sha(canonical(values)),'reported_hash':branch['state_sha256'],'matched':sha(canonical(values))==branch['state_sha256']})
    branch_checks+=1
    if handle==comp['output_handle']:expected.extend(values)
   assert any(b['handle']==comp['output_handle'] for b in comp['branches'])
  actual={p['track_id']:p for p in pred['predictions']};wanted={p['track_id']:p for p in expected}
  assert len(wanted)==len(expected) and actual.keys()==wanted.keys()
  for track,e in wanted.items():
   a=actual[track];assert a['class_label']==e['class_label']
   for key in ['mean','covariance','score']:
    assert np.allclose(a[key],e[key],atol=1e-4,rtol=1e-4),(case,t,track,key)
   max_mean=max(max_mean,float(np.max(np.abs(np.asarray(a['mean'])-e['mean']))));max_cov=max(max_cov,float(np.max(np.abs(np.asarray(a['covariance'])-e['covariance']))));max_score=max(max_score,abs(a['score']-e['score']));observed+=1
 db.close();reports.append({'case':case,'all_events':21,'prediction_rows':observed,'branches_reconstructed':branch_checks,'maximum_mean_error':max_mean,'maximum_covariance_error':max_cov,'maximum_score_error':max_score})
result={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':sha(Path(__file__).read_bytes()),'reports':reports,'all42_current_output_continuous_states_independently_recomputed':True,'atol':1e-4,'rtol':1e-4,'all_saved_state_branch_output_hashes_verified':all(stored_branch_hash_checks),'all_branch_state_hashes_verified':all(x['matched'] for x in branch_hash_checks),'branch_hash_checks':len(branch_hash_checks),'independent_stored_root_state_checks':len(stored_state_checks),'all_stored_root_states_numerically_verified':True,'maximum_stored_state_mean_error':max(x['mean_error'] for x in stored_state_checks),'maximum_stored_state_covariance_error':max(x['covariance_error'] for x in stored_state_checks),'branch_hash_mismatches':[x for x in branch_hash_checks if not x['matched']],'independent_recovery_witness_complete':False,'full_F_acceptance':False}
(R/'independent-continuous-state-admission.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='branch_hash_mismatches'},indent=2))
