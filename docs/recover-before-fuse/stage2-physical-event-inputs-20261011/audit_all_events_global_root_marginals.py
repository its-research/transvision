"""Full legal posterior final-output root-Hamming risk via marked-root expectation DP."""
from pathlib import Path
import json,sqlite3,math,datetime,hashlib
import numpy as np
R=Path(__file__).resolve().parent/'full-readback-9bd5ab6dde264728ab4b4195c63c8c21';reports=[]
for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
 folder=R/case;obs=json.loads((folder/'input.json').read_bytes())['observations'];rows=json.loads((folder/'factors.json').read_bytes())['rows'];N=len(obs)
 db=sqlite3.connect((folder/'tracker.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True);c=json.loads((folder/'2000000-audit.json').read_bytes())['components'][0];assert c['nodes']==N
 cid=c['component'];h=c['output_handle'];chosen={}
 while h:
  parent,depth,root=db.execute(f'SELECT parent,depth,root FROM pc{cid}_prefixes WHERE h=?',(h,)).fetchone();chosen[depth-1]=root;h=parent
 db.close();assert len(chosen)==N
 last_use=list(range(N))
 for i,row in enumerate(rows):
  for p,w in row['choices']:
   if p>=0:last_use[p]=max(last_use[p],i)
  for j in range(i):
   if (obs[j]['source_id'],obs[j]['frame_id'])==(obs[i]['source_id'],obs[i]['frame_id']):last_use[j]=max(last_use[j],i)
 weights=[[(p,math.exp(w)) for p,w in row['choices']] for row in rows];root_checks=[]
 marginals=np.zeros((N,N),dtype=np.float64)
 event_counts={e['available_observations']:e for e in json.loads((folder/'input.json').read_bytes())['schedule']}
 event_marginals={n:np.zeros((n,n),dtype=np.float64) for n in event_counts}
 for marked in range(N):
  targets=set(range(N));states={():(1.,np.zeros(N))};live=[];log_z=0.;peak=1
  for i,row in enumerate(weights):
   next_live=[j for j in live+[i] if last_use[j]>i];position={j:k for k,j in enumerate(live)};forbidden_positions=[position[j] for j in live if (obs[j]['source_id'],obs[j]['frame_id'])==(obs[i]['source_id'],obs[i]['frame_id'])];next_states={}
   for labels,(mass,reward) in states.items():
    forbidden={labels[k] for k in forbidden_positions};birth=-1 if i==marked else max(labels,default=-1)+1
    for p,w in row:
     root=birth if p<0 else labels[position[p]]
     if p>=0 and root in forbidden:continue
     retained=[root if j==i else labels[position[j]] for j in next_live];renumber={};key=tuple(-1 if v==-1 else renumber.setdefault(v,len(renumber)) for v in retained)
     value=reward*w
     if root==-1:value=value.copy();value[i]+=mass*w
     if key in next_states:
      m,q=next_states[key];q+=value;next_states[key]=(m+mass*w,q)
     else:next_states[key]=(mass*w,value)
   normalizer=math.fsum(m for m,q in next_states.values());assert normalizer>0
   log_z+=math.log(normalizer);states={k:(m/normalizer,q/normalizer) for k,(m,q) in next_states.items()};live=next_live;peak=max(peak,len(states))
   if i+1 in event_counts and marked<i+1:
    current=sum((q for m,q in states.values()),np.zeros(N));event_marginals[i+1][:,marked]=current[:i+1]
  assert live==[] and len(states)==1
  correctness=sum((q for m,q in states.values()),np.zeros(N));assert np.all(correctness>=-1e-4) and np.all(correctness<=1.+1e-4)
  marginals[:,marked]=correctness
  root_checks.append({'marked_birth_root':marked,'target_nodes':sorted(targets),'expected_correct_nodes':float(sum(correctness[i] for i in range(N) if chosen[i]==marked)),'log_Z':log_z,'peak_states':peak})
 assert np.allclose(marginals.sum(axis=1),1.,atol=1e-4,rtol=1e-4)
 best_roots=marginals.argmax(axis=1).tolist();parents=[];slots=set();legal=True
 for i,root in enumerate(best_roots):
  candidates=[p for p,w in rows[i]['choices'] if (p==-1 and root==i) or (p>=0 and best_roots[p]==root)]
  if not candidates:legal=False;break
  parent=min(candidates);slot=(obs[i]['source_id'],obs[i]['frame_id'],root)
  if slot in slots:legal=False;break
  slots.add(slot);parents.append(parent)
 lower=1.-float(marginals.max(axis=1).mean())
 all_event_reports=[]
 db=sqlite3.connect((folder/'tracker.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
 for n,e in event_counts.items():
  probabilities=event_marginals[n];assert np.allclose(probabilities.sum(axis=1),1.,atol=1e-4,rtol=1e-4)
  current=json.loads((folder/(e['event_id']+'-audit.json')).read_bytes())['components'][0];assert current['nodes']==n
  h=current['output_handle'];selected={}
  while h:
   parent,depth,root=db.execute(f'SELECT parent,depth,root FROM pc{cid}_prefixes WHERE h=?',(h,)).fetchone();selected[depth-1]=root;h=parent
  assert len(selected)==n
  best=probabilities.argmax(axis=1).tolist();witness=[];used=set();valid=True
  for i,root in enumerate(best):
   candidates=[p for p,w in rows[i]['choices'] if (p==-1 and root==i) or (p>=0 and best[p]==root)]
   slot=(obs[i]['source_id'],obs[i]['frame_id'],root)
   if not candidates or slot in used:valid=False;break
   used.add(slot);witness.append(min(candidates))
  selected_risk=1.-sum(probabilities[i,selected[i]] for i in range(n))/n;optimal_lower=1.-float(probabilities.max(axis=1).mean())
  all_event_reports.append({'event_id':e['event_id'],'observations':n,'full_posterior_selected_risk':selected_risk,'independent_Bayes_lower':optimal_lower,'rowwise_optimum_has_legal_history':valid,'optimal_root_assignment':best if valid else None,'optimal_parent_witness':witness if valid else None,'global_all_legal_model_regret':selected_risk-optimal_lower if valid else None,'full_root_marginals':probabilities.tolist(),'no_future_factor_used':True})
 db.close()
 expected_correct=math.fsum(x['expected_correct_nodes'] for x in root_checks);risk=1.-expected_correct/N
 base=json.loads((R/'independent-full-partition-dp-admission.json').read_bytes())['reports'];reference=next(x for x in base if x['case']==case)['events'][-1]['log_Z'];assert all(abs(x['log_Z']-reference)<1e-4 for x in root_checks)
 reports.append({'case':case,'observations':N,'final_event_id':'2000000','full_posterior_selected_output_risk':risk,'expected_correct_root_assignments':expected_correct,'all_event_reports':all_event_reports,'root_queries':root_checks,'full_root_marginals':marginals.tolist(),'independent_Bayes_lower':lower,'rowwise_optimum_has_legal_history':legal,'optimal_root_assignment':best_roots if legal else None,'optimal_parent_witness':parents if legal else None,'global_all_legal_model_regret':risk-lower if legal else None,'same_Z_all_queries_verified':True});print(json.dumps({'case':case,'full_posterior_final_risk':risk,'all_events':len(all_event_reports),'global_optimum_legal_all_events':all(e['rowwise_optimum_has_legal_history'] for e in all_event_reports),'Bayes_lower':lower,'global_regret':risk-lower if legal else None}),flush=True)
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reports':reports,'full_support_final_selected_output_root_Hamming_risk_verified':True,'global_all_legal_action_optimum_or_regret_verified':all(e['rowwise_optimum_has_legal_history'] for x in reports for e in x['all_event_reports']),'numerics':'float64 full legal sum; no formal interval certificate','truth_labels_used':False,'candidate_truncation':False,'full_F_acceptance':False}
(R/'independent-all-events-global-root-marginal-admission.json').write_text(json.dumps(out,indent=2))
