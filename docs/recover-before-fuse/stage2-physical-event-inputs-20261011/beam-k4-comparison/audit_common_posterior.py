"""Independent K4 action risk against full legal posterior; no production imports."""
from pathlib import Path
import json,hashlib,sqlite3,math,datetime
Q=Path(__file__).resolve().parent;P=Q.parent;R=Q/'full-readback-f1f4c1ede3264cc0834e0e14bb5fb844';B=P/'full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
sha=lambda b:hashlib.sha256(b).hexdigest()
reference=B/'independent-all-events-global-root-marginal-admission.json';full=json.loads(reference.read_bytes());assert full['global_all_legal_action_optimum_or_regret_verified']
reports=[]
for report in full['reports']:
 case=report['case'];folder=R/case
 pins={}
 for name in ['input.json','factors.json']:
  assert (folder/name).read_bytes()==(B/case/name).read_bytes();pins[name]=sha((folder/name).read_bytes())
 obs=json.loads((folder/'input.json').read_bytes())['observations'];rows=json.loads((folder/'factors.json').read_bytes())['rows']
 db=sqlite3.connect((folder/'tracker.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True);events=[]
 for e in report['all_event_reports']:
  a=json.loads((folder/(e['event_id']+'-audit.json')).read_bytes());c=a['components'][0];n=e['observations'];assert c['nodes']==n
  selected={};h=c['output_handle']
  while h:
   parent,depth,root=db.execute(f"SELECT parent,depth,root FROM pc{c['component']}_prefixes WHERE h=?",(h,)).fetchone();selected[depth-1]=root;h=parent
  assert len(selected)==n;slots=set();witness=[]
  for i in range(n):
   root=selected[i];parents=[p for p,w in rows[i]['choices'] if (p<0 and root==i) or (p>=0 and selected[p]==root)]
   slot=(obs[i]['source_id'],obs[i]['frame_id'],root);assert parents and slot not in slots;slots.add(slot);witness.append(min(parents))
  probabilities=e['full_root_marginals'];risk=1.-math.fsum(probabilities[i][selected[i]] for i in range(n))/n;lower=e['independent_Bayes_lower'];assert risk>=lower-1e-4
  events.append({'event_id':e['event_id'],'observations':n,'beam_full_posterior_risk':risk,'recoverable_full_posterior_risk':e['full_posterior_selected_risk'],'Bayes_risk':lower,'beam_global_legal_model_regret':risk-lower,'recoverable_global_legal_model_regret':e['global_all_legal_model_regret'],'beam_selected_legal_parent_witness':witness,'beam_output_roots':[selected[i] for i in range(n)]})
 db.close();reports.append({'case':case,'identical_input_factor_sha256':pins,'events':events,'final':events[-1]})
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':sha(Path(__file__).read_bytes()),'full_posterior_reference_sha256':sha(reference.read_bytes()),'reports':reports,'all42_legal_selected_actions_and_full_model_risks_verified':True,'truth_label_risk':False,'same_resource_comparison':False,'native_MHT':False,'formal_interval_certificate':False,'full_F_acceptance':False}
(R/'independent-common-full-posterior-comparison.json').write_text(json.dumps(out,indent=2));print(json.dumps({x['case']:{k:v for k,v in x['final'].items() if 'witness' not in k and 'roots' not in k} for x in reports},indent=2))
