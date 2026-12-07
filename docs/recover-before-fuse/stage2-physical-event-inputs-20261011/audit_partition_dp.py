"""Full-stream legal-history sum using exact live-root equivalence state merging.
Float64 arithmetic: no formal interval certificate and no beam truncation.
"""
from pathlib import Path
import json,math,hashlib,datetime
R=Path(__file__).resolve().parent/'full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
reports=[]
for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
 folder=R/case;inp=json.loads((folder/'input.json').read_bytes());obs=inp['observations'];rows=json.loads((folder/'factors.json').read_bytes())['rows'];N=len(obs)
 last_use=list(range(N))
 for i,row in enumerate(rows):
  for p,w in row['choices']:
   assert p==-1 or 0<=p<i
   if p>=0:last_use[p]=max(last_use[p],i)
  for j in range(i):
   if (obs[j]['source_id'],obs[j]['frame_id'])==(obs[i]['source_id'],obs[i]['frame_id']):last_use[j]=max(last_use[j],i)
 states={():1.};live=[];log_z=0.;max_states=1;operations=0;event_counts={e['available_observations']:e for e in inp['schedule']};events=[]
 for i,row in enumerate(rows):
  next_live=[j for j in live+[i] if last_use[j]>i];next_states={}
  position={j:k for k,j in enumerate(live)}
  forbidden_positions=[position[j] for j in live if (obs[j]['source_id'],obs[j]['frame_id'])==(obs[i]['source_id'],obs[i]['frame_id'])]
  for labels,mass in states.items():
   forbidden={labels[k] for k in forbidden_positions};birth=max(labels,default=-1)+1
   for p,w in row['choices']:
    root=birth if p<0 else labels[position[p]]
    if p>=0 and root in forbidden:continue
    retained=[root if j==i else labels[position[j]] for j in next_live];renumber={};key=tuple(renumber.setdefault(v,len(renumber)) for v in retained)
    next_states.setdefault(key,[]).append(mass*math.exp(w));operations+=1
  summed={k:math.fsum(v) for k,v in next_states.items()};normalizer=math.fsum(summed.values());assert normalizer>0 and math.isfinite(normalizer)
  log_z+=math.log(normalizer);states={k:v/normalizer for k,v in summed.items()};live=next_live;max_states=max(max_states,len(states))
  if i+1 in event_counts:
   e=event_counts[i+1];a=json.loads((folder/(e['event_id']+'-audit.json')).read_bytes());assert len(a['components'])==1
   c=a['components'][0];retained=c['log_retained'];upper=c['log_partition_upper'];assert retained<=log_z+1e-4 and log_z<=upper+1e-4
   true_omitted=max(0.,-math.expm1(min(0.,retained-log_z)));assert true_omitted<=c['eta_upper']+1e-4
   events.append({'event_id':e['event_id'],'observations':i+1,'log_Z':log_z,'retained_log_mass':retained,'reported_log_partition_upper':upper,'omitted_mass_from_Z':true_omitted,'reported_eta_upper':c['eta_upper'],'live_states':len(states)})
 assert len(events)==21 and live==[] and len(states)==1
 reports.append({'case':case,'full_observations':N,'full_events':21,'maximum_live_equivalence_states':max_states,'legal_transitions_summed':operations,'events':events})
 print(json.dumps({'case':case,'full_events':21,'maximum_live_states':max_states,'transitions':operations}),flush=True)
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reports':reports,'full_stream_Z_algorithmically_summed':True,'all42_retained_Z_upper_and_eta_relations_verified':True,'numerics':'Float64 sum with per-row normalization; no interval certification','candidate_truncation':False,'formal_interval_certificate':False,'full_F_acceptance':False}
(R/'independent-full-partition-dp-admission.json').write_text(json.dumps(out,indent=2))
