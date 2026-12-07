"""Source-bound arithmetic diagnosis of sealed synthetic reports; does not rerun producer or numeric engines."""
from pathlib import Path
import datetime,hashlib,json,math
D=Path(__file__).resolve().parent.parent;P=Path(__file__).resolve().parent
R=D/'stage2-physical-event-inputs-20261011/full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
REVALIDATION=D/'stage2-physical-evidence-revalidation-20261021T204134.json'
EXPECTED='c7d1ce6a805ec773060dfc6f1b38647fb1073949c8e513e9b63dab52d879d69b'

def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def main():
 assert sha(REVALIDATION)==EXPECTED
 manifest=json.loads(REVALIDATION.read_bytes());pins={str(Path(k).resolve()):v for k,v in manifest['files'].items()};used=[]
 def load(f):
  f=Path(f);b=f.read_bytes();pin=pins[str(f.resolve())];assert len(b)==pin['bytes'] and hashlib.sha256(b).hexdigest()==pin['sha256'];used.append({'path':str(f),'bytes':len(b),'sha256':pin['sha256']});return json.loads(b)
 dec=load(R/'independent-full-partition-decimal-admission.json');reg=load(R/'independent-all-events-global-regret-bound-admission.json');marg=load(R/'independent-all-events-global-root-marginal-admission.json')
 retained=load(R/'independent-retained-decision-admission.json'); candidates={(s['case'],e['event_id']):e for s in retained['reports'] for e in s['events']};assert retained['all42_retained_risks_relaxation_gaps_and_candidate_regrets_verified']
 assert dec['all42_retained_Z_upper_and_eta_relations_verified'] and reg['all42_legal_optimal_witnesses_and_global_regret_bounds_verified']
 assert reg['marginal_evidence_sha256']==sha(R/'independent-all-events-global-root-marginal-admission.json')
 decimal={(s['case'],e['event_id']):e for s in dec['reports'] for e in s['events']};risks={(e['case'],e['event_id']):e for e in reg['rows']};full={(s['case'],e['event_id']):e for s in marg['reports'] for e in s['all_event_reports']}
 assert set(decimal)==set(risks)==set(full)==set(candidates) and len(decimal)==42
 rows=[]
 for (case,event),z in sorted(decimal.items(),key=lambda x:(x[0][0],int(x[0][1]))):
  a=load(R/case/(event+'-audit.json'));assert str(a['event_id'])==event and len(a['components'])==1
  c=a['components'][0];assert c['weight']==1.0
  eta=float(c['eta_upper']);kappa=float(c['decision']['optimization_gap']);bound=float(a['model_regret_upper']);truth=full[(case,event)];risk=risks[(case,event)]
  assert abs(eta-z['reported_eta_upper'])<1e-8 and abs(bound-risk['reported_risk_bound'])<1e-8
  assert abs(bound-min(1.0,eta+kappa))<1e-8
  assert abs(kappa-(c['decision']['conditional_risk']-c['decision']['relaxed_bayes_lower']))<1e-8
  exact_eta=float(z['omitted_mass_from_Z']);assert -.00000001<=exact_eta<=eta+1e-8
  regret=float(risk['global_regret']);assert abs(regret-truth['global_all_legal_model_regret'])<1e-8 and regret<=bound+1e-8
  assert truth['rowwise_optimum_has_legal_history'] and truth['no_future_factor_used']
  assert abs(regret-(truth['full_posterior_selected_risk']-truth['independent_Bayes_lower']))<1e-8
  candidate_record=candidates[(case,event)];assert abs(kappa-candidate_record['same_candidate_regret'])<1e-8;assert candidate_record['output_equals_fallback']==(c['output_handle']==c['fallback_handle']);assert candidate_record['output_equals_fallback']==a['global_fallback_used']
  exact_mass_counterfactual=min(1.0,exact_eta+kappa)
  rows.append({'case':case,'event_id':event,'eta_upper':eta,'eta_from_existing_Decimal80_partition':exact_eta,'eta_upper_slack':eta-exact_eta,'kappa_reported_optimization_gap':kappa,'unclipped_eta_plus_kappa':eta+kappa,'reported_bound':bound,'model_regret_from_existing_independent_legal_optimum':regret,'bound_minus_model_regret':bound-regret,'bound_using_existing_exact_mass_only_diagnostic':exact_mass_counterfactual,'reported_saturated':bound==1.0,'still_saturated_with_existing_exact_mass':exact_mass_counterfactual==1.0,'kappa_exceeds_eta_upper':kappa>eta,'same_candidate_retained_regret':candidate_record['same_candidate_regret'],'selected_equals_fallback':candidate_record['output_equals_fallback'],'best_active_plus_fallback_risk':candidate_record['best_same_candidate_retained_risk'],'best_candidate_reaches_recorded_relaxation_lower':abs(candidate_record['best_same_candidate_retained_risk']-c['decision']['relaxed_bayes_lower'])<1e-8,'output_recovery_records':sum(len(x['recovery_events']) for x in a['components'])})
 groups=[]
 for case in sorted({r['case'] for r in rows}):
  rs=[r for r in rows if r['case']==case];sat=[r for r in rs if r['reported_saturated']]
  groups.append({'case':case,'events':len(rs),'reported_saturated_events':len(sat),'exact_mass_still_saturated_events':sum(r['still_saturated_with_existing_exact_mass'] for r in rs),'kappa_exceeds_eta_events':sum(r['kappa_exceeds_eta_upper'] for r in rs),'first_saturated_event':next((r for r in rs if r['reported_saturated']),None),'max_eta_upper_slack':max(r['eta_upper_slack'] for r in rs),'max_bound_minus_model_regret':max(r['bound_minus_model_regret'] for r in rs),'output_recovery_records':sum(r['output_recovery_records'] for r in rs),'selected_fallback_events':sum(r['selected_equals_fallback'] for r in rs),'positive_same_candidate_regret_events':sum(r['same_candidate_retained_regret']>1e-8 for r in rs),'best_candidate_reaches_relaxed_lower_events':sum(r['best_candidate_reaches_recorded_relaxation_lower'] for r in rs)})
 result={'at':datetime.datetime.now().astimezone().isoformat(),'scope':'new arithmetic decomposition of unchanged two synthetic streams; all42 original audit bytes and existing exact-Z/independent regret reports verified','revalidation_sha256':EXPECTED,'entry_sha256':sha(__file__),'inputs_full_SHA':used,'events':42,'rows':rows,'per_stream':groups,'original_bound_formula_verified_all42':'min(1, eta_upper + kappa), unit weight single component in every recorded event','reported_saturated_events':sum(r['reported_saturated'] for r in rows),'exact_mass_still_saturated_events':sum(r['still_saturated_with_existing_exact_mass'] for r in rows),'truth_risk_or_recovery_advantage_proven':False,'formal_interval_certificate':False,'new_numeric_engine_recomputation':False,'model_budget_or_config_selection':False,'producer_retry_executed':False,'full_F_accepted':False,'interpretation':'Exact retained-mass substitution is an offline diagnostic only, not an online certificate. Kappa is selected conditional risk minus a relaxed conditional Bayes lower bound. In these42 events it also matches the independently recorded active-plus-fallback candidate regret; a candidate attains the recorded relaxation lower bound. This arithmetic join does not rerun action selection, demonstrate an online fix, or establish physical identity quality. Existing all-legal full-model regret is distinct from physical identity truth risk. No recovery record was observed, so these streams do not demonstrate recovery advantage.'}
 assert result['reported_saturated_events']==35
 out=P/'all42-bound-slack-and-fallback-diagnostic-v2.json'
 with out.open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'result':str(out),'sha256':sha(out),'reported_saturated_events':result['reported_saturated_events'],'exact_mass_still_saturated_events':result['exact_mass_still_saturated_events'],'per_stream':groups}))
if __name__=='__main__':main()
