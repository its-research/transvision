"""Post hoc true-identity partition diagnosis, never an inference input or MOT metric."""
from pathlib import Path
import json,sqlite3,hashlib,datetime,collections
P=Path(__file__).resolve().parent
runs={'recoverable':P/'full-readback-9bd5ab6dde264728ab4b4195c63c8c21','irreversible_K4':P/'beam-k4-comparison/full-readback-f1f4c1ede3264cc0834e0e14bb5fb844'}
sha=lambda b:hashlib.sha256(b).hexdigest();reports=[];pins={}
for method,R in runs.items():
 receipt=json.loads((R/'independent-byte-readback.json').read_bytes())
 for name,spec in receipt['metadata']['manifest']['files'].items():
  b=(R/name).read_bytes();assert len(b)==spec['bytes'] and sha(b)==spec['sha256']
 for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
  F=R/case;inp=json.loads((F/'input.json').read_bytes());assert inp['contains_evaluator_identity'] is False
  truthfile=P/(case+'-evaluator-only.json');truth=json.loads(truthfile.read_bytes())['truth'];pins[str(truthfile)]=sha(truthfile.read_bytes());labels={x['node_id']:x['evaluator_identity'] for x in truth};obs=inp['observations'];assert set(labels)=={o['node_id'] for o in obs}
  db=sqlite3.connect((F/'tracker.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True);events=[]
  for event in inp['schedule']:
   a=json.loads((F/(event['event_id']+'-audit.json')).read_bytes());n=event['available_observations'];roots={}
   for c in a['components']:
    mapping=dict(db.execute('SELECT local_i,global_i FROM component_members WHERE component=?',(c['component'],)));h=c['output_handle']
    while h:
     h,depth,root=db.execute(f"SELECT parent,depth,root FROM pc{c['component']}_prefixes WHERE h=?",(h,)).fetchone();roots[mapping[depth-1]]=(c['component'],root)
   assert set(roots)==set(range(n));tp=fp=fn=tn=0
   for i in range(n):
    for j in range(i):
     same=labels[obs[i]['node_id']]==labels[obs[j]['node_id']];joined=roots[i]==roots[j]
     if same and joined:tp+=1
     elif joined:fp+=1
     elif same:fn+=1
     else:tn+=1
   clusters=collections.defaultdict(set);identity_clusters=collections.defaultdict(set)
   for i,root in roots.items():
    label=labels[obs[i]['node_id']];clusters[root].add(label);identity_clusters[label].add(root)
   p=json.loads((F/(event['event_id']+'-prediction.json')).read_bytes())
   events.append({'event_id':event['event_id'],'observations':n,'true_positive_same_identity_pairs':tp,'false_merged_identity_pairs':fp,'missed_same_identity_pairs':fn,'true_negative_pairs':tn,'pair_precision':tp/(tp+fp) if tp+fp else None,'pair_recall':tp/(tp+fn) if tp+fn else None,'identity_partition_clusters':len(clusters),'mixed_identity_clusters':sum(len(x)>1 for x in clusters.values()),'clusters_per_true_identity':{k:len(v) for k,v in identity_clusters.items()},'current_output_boxes':len(p['predictions']),'recovery_records':sum(len(c.get('recovery_events',[])) for c in a['components'])})
  db.close();reports.append({'method':method,'case':case,'events':events,'final':events[-1]})
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':sha(Path(__file__).read_bytes()),'truth_sha256':pins,'all_registered_input_output_bytes_rechecked':True,'reports':reports,'scope':'153 fixed synthetic observations,42 events per method; all unordered observation pairs at each prefix','evaluator_truth_used_only_post_hoc':True,'not_HOTA_IDF1_IDS_Frag_or_detection_matching':True,'same_resource_comparison':False,'full_K_acceptance':False,'full_A_K_acceptance':False}
(P/'independent-evaluator-identity-partition-diagnosis.json').write_text(json.dumps(out,indent=2));print(json.dumps([{k:v for k,v in r.items() if k!='events'} for r in reports],indent=2))
