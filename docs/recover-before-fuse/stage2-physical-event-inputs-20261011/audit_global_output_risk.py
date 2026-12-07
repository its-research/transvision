"""Full legal posterior final-output root-Hamming risk via marked-root expectation DP."""
from pathlib import Path
import json,sqlite3,math,datetime,hashlib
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
 for marked in sorted(set(chosen.values())):
  targets={i for i,r in chosen.items() if r==marked};states={():(1.,0.)};live=[];log_z=0.;peak=1
  for i,row in enumerate(weights):
   next_live=[j for j in live+[i] if last_use[j]>i];position={j:k for k,j in enumerate(live)};forbidden_positions=[position[j] for j in live if (obs[j]['source_id'],obs[j]['frame_id'])==(obs[i]['source_id'],obs[i]['frame_id'])];next_states={}
   for labels,(mass,reward) in states.items():
    forbidden={labels[k] for k in forbidden_positions};birth=-1 if i==marked else max(labels,default=-1)+1
    for p,w in row:
     root=birth if p<0 else labels[position[p]]
     if p>=0 and root in forbidden:continue
     retained=[root if j==i else labels[position[j]] for j in next_live];renumber={};key=tuple(-1 if v==-1 else renumber.setdefault(v,len(renumber)) for v in retained)
     increment=int(i in targets and root==-1);m,q=next_states.get(key,(0.,0.));next_states[key]=(m+mass*w,q+(reward+mass*increment)*w)
   normalizer=math.fsum(m for m,q in next_states.values());assert normalizer>0
   log_z+=math.log(normalizer);states={k:(m/normalizer,q/normalizer) for k,(m,q) in next_states.items()};live=next_live;peak=max(peak,len(states))
  assert live==[] and len(states)==1
  correctness=math.fsum(q for m,q in states.values());assert -1e-4<=correctness<=len(targets)+1e-4
  root_checks.append({'marked_birth_root':marked,'target_nodes':sorted(targets),'expected_correct_nodes':correctness,'log_Z':log_z,'peak_states':peak})
 expected_correct=math.fsum(x['expected_correct_nodes'] for x in root_checks);risk=1.-expected_correct/N
 base=json.loads((R/'independent-full-partition-dp-admission.json').read_bytes())['reports'];reference=next(x for x in base if x['case']==case)['events'][-1]['log_Z'];assert all(abs(x['log_Z']-reference)<1e-4 for x in root_checks)
 reports.append({'case':case,'observations':N,'final_event_id':'2000000','full_posterior_selected_output_risk':risk,'expected_correct_root_assignments':expected_correct,'root_queries':root_checks,'same_Z_all_queries_verified':True});print(json.dumps({'case':case,'full_posterior_final_risk':risk,'marked_queries':len(root_checks)}),flush=True)
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reports':reports,'full_support_final_selected_output_root_Hamming_risk_verified':True,'global_all_legal_action_optimum_or_regret_verified':False,'numerics':'float64 full legal sum; no formal interval certificate','truth_labels_used':False,'candidate_truncation':False,'full_F_acceptance':False}
(R/'independent-global-output-risk-admission.json').write_text(json.dumps(out,indent=2))
