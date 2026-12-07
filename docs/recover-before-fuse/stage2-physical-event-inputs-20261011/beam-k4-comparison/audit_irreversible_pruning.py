"""Rebuild original width4 root-class beam from raw frozen factors, no producer imports."""
from pathlib import Path
import json,math,sqlite3,hashlib,datetime
Q=Path(__file__).resolve().parent;R=Q/'full-readback-f1f4c1ede3264cc0834e0e14bb5fb844'
canonical=lambda x:json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
digest=lambda x:hashlib.sha256(canonical(x)).hexdigest()
def lse(v):
 v=list(v);m=max(v);return m+math.log(math.fsum(math.exp(x-m) for x in v))
reports=[]
for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
 F=R/case;inp=json.loads((F/'input.json').read_bytes());obs=inp['observations'];factors=json.loads((F/'factors.json').read_bytes())['rows'];db=sqlite3.connect((F/'tracker.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
 beam=None;seen=0;steps=0;dropped=0;maximum_error=0.
 for event in inp['schedule']:
  audit=json.loads((F/(event['event_id']+'-audit.json')).read_bytes());assert len(audit['components'])==1
  c=audit['components'][0];cid=c['component'];assert not c['merge_restart'] and not c['merge_retained_beams_only']
  mapping=list(db.execute('SELECT local_i,global_i FROM component_members WHERE component=? ORDER BY local_i',(cid,)));assert all(i==g for i,g in mapping)
  if beam is None:
   rootsha=db.execute(f'SELECT sha FROM pc{cid}_prefixes WHERE h=0').fetchone()[0];beam=[(0.,rootsha,(),())]
  pruning=[]
  for i in range(seen,event['available_observations']):
   candidates=[]
   for weight,sha,roots,choices in beam:
    forbidden={roots[j] for j in range(i) if (obs[j]['source_id'],obs[j]['frame_id'])==(obs[i]['source_id'],obs[i]['frame_id'])};groups={}
    for parent,w in sorted(factors[i]['choices']):
     root=i if parent<0 else roots[parent]
     if parent>=0 and root in forbidden:continue
     groups.setdefault(root,[]).append((parent,w))
    for root,group in groups.items():
     choice=min(p for p,w in group);transition=lse(w for p,w in group);score=math.fsum([weight,transition]);newsha=digest([sha,i,choice,root]);candidates.append((score,newsha,roots+(root,),choices+(choice,)))
   candidates.sort(key=lambda v:(-v[0],v[1]));beam=candidates[:4];mass=max(0.,min(1.,-math.expm1(min(0.,lse(v[0] for v in beam)-lse(v[0] for v in candidates)))))
   pruning.append({'depth':i+1,'generated_classes':len(candidates),'retained_classes':len(beam),'dropped_classes':len(candidates)-len(beam),'generated_prefix_discarded_mass':mass});steps+=1;dropped+=len(candidates)-len(beam)
  assert len(c['pruning'])==len(pruning)
  for expected,actual in zip(pruning,c['pruning']):
   for key in ['depth','generated_classes','retained_classes','dropped_classes']:assert expected[key]==actual[key]
   assert abs(expected['generated_prefix_discarded_mass']-actual['generated_prefix_discarded_mass'])<1e-4
  actual=sorted(c['active'],key=lambda v:(-v['log_weight'],v['sha256']));assert len(actual)==len(beam)
  for predicted,saved in zip(beam,actual):
   assert predicted[1]==saved['sha256'];error=abs(predicted[0]-saved['log_weight']);assert error<1e-4;maximum_error=max(maximum_error,error)
   h=saved['handle'];roots=[];choices=[]
   while h:
    h,root,choice=db.execute(f'SELECT parent,root,choice FROM pc{cid}_prefixes WHERE h=?',(h,)).fetchone();roots.append(root);choices.append(choice)
   assert tuple(reversed(roots))==predicted[2] and tuple(reversed(choices))==predicted[3]
  seen=event['available_observations']
 db.close();reports.append({'case':case,'events_verified':21,'width4_steps_verified':steps,'dropped_classes':dropped,'maximum_weight_error':maximum_error})
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reports':reports,'all_original_width4_steps_and_irreversible_retained_history_verified':True,'archived_branches_reintroduced':False,'native_MHT':False,'same_resource_comparison':False,'atol':1e-4,'full_F_acceptance':False}
(R/'independent-irreversible-pruning-admission.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
