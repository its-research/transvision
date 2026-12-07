"""Independent retained posterior root-Hamming risk and same candidate-action regret."""
from pathlib import Path
import json,sqlite3,math,hashlib,datetime
R=Path(__file__).resolve().parent/'full-readback-9bd5ab6dde264728ab4b4195c63c8c21';reports=[]
assert json.loads((R/'independent-frontier-mass-admission.json').read_bytes())['all42_event_legal_disjoint_prefixes_and_mass_arithmetic_verified']
for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
 db=sqlite3.connect((R/case/'tracker.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True);events=[]
 for t in range(0,2000001,100000):
  audit=json.loads((R/case/(str(t)+'-audit.json')).read_bytes());assert len(audit['components'])==1;c=audit['components'][0];cid=c['component'];scope=c['decision_indices'];assert scope and c['active']
  prefixes={h:(parent,depth,root) for h,parent,depth,root in db.execute(f'SELECT h,parent,depth,root FROM pc{cid}_prefixes')}
  def roots(h):
   result={}
   while h:
    parent,depth,root=prefixes[h];result[depth-1]=root;h=parent
   return tuple(result[i] for i in scope)
  marginal=[{} for _ in scope]
  for leaf in c['active']:
   probability=math.exp(leaf['log_weight']-c['log_retained'])
   for row,root in zip(marginal,roots(leaf['handle'])):row[root]=row.get(root,0.)+probability
  assert all(abs(math.fsum(row.values())-1.)<1e-4 for row in marginal)
  def risk(h):return math.fsum(1.-row.get(root,0.) for row,root in zip(marginal,roots(h)))/len(scope)
  candidates={leaf['handle'] for leaf in c['active']}|{c['fallback_handle']};risks={h:risk(h) for h in candidates};chosen=c['output_handle'];assert chosen in candidates
  lower=max(0.,math.fsum(1.-max(row.values()) for row in marginal)/len(scope));selected=risk(chosen);gap=max(0.,selected-lower);bound=min(1.,c['eta_upper']+gap);d=c['decision']
  for actual,expected in [(d['conditional_risk'],selected),(d['relaxed_bayes_lower'],lower),(d['optimization_gap'],gap),(d['risk_bound'],bound)]:assert abs(actual-expected)<1e-4
  best=min(risks.values());regret=max(0.,selected-best);assert regret<=gap+1e-4
  events.append({'event_id':str(t),'same_candidate_action_count':len(candidates),'chosen_retained_risk':selected,'best_same_candidate_retained_risk':best,'same_candidate_regret':regret,'reported_relaxation_gap':gap,'reported_eta':c['eta_upper'],'verified_model_bound':bound,'output_equals_fallback':chosen==c['fallback_handle']})
 db.close();reports.append({'case':case,'all_events':21,'events':events})
out={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'auditor_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reports':reports,'all42_retained_risks_relaxation_gaps_and_candidate_regrets_verified':True,'scope':'retained posterior and active-plus-fallback candidate action set only','global_posterior_or_all_legal_action_regret_verified':False,'real_identity_risk_claim':False,'full_F_acceptance':False}
(R/'independent-retained-decision-admission.json').write_text(json.dumps(out,indent=2));print(json.dumps({'all42_verified':True,'maximum_candidate_regret':max(e['same_candidate_regret'] for r in reports for e in r['events']),'global_all_legal_regret':False}))
