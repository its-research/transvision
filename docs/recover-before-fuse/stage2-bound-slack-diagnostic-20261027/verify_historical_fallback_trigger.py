"""Check exact historical source and unchanged fallback decisions; no producer rerun."""
from pathlib import Path
import ast,datetime,hashlib,json
P=Path(__file__).resolve().parent;D=P.parent;R=D/'stage2-physical-event-inputs-20261011/full-readback-9bd5ab6dde264728ab4b4195c63c8c21'
S=Path('/Volumes/Data/test/recover-before-fuse/source-freezes/rbf-final-refit-priority-export-consumer-v1-20261005/source/transvision/models/event_track_v2x/persistent_component_tracking.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 contract=R/'execution-contract.json';m=D/'stage2-physical-evidence-revalidation-20261021T204134.json';assert sha(m)=='c7d1ce6a805ec773060dfc6f1b38647fb1073949c8e513e9b63dab52d879d69b';pins=json.loads(m.read_bytes())['files']
 def verify(f):
  f=Path(f);pin=next(v for k,v in pins.items() if Path(k).resolve()==f.resolve());assert f.stat().st_size==pin['bytes'] and sha(f)==pin['sha256'];return json.loads(f.read_bytes())
 c=verify(contract);assert sha(S)==c['source_pins']['transvision/models/event_track_v2x/persistent_component_tracking.py'];source=S.read_text();tree=ast.parse(source)
 statement=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='fallback_used' for t in n.targets));expected=ast.parse('fallback_used = self.config.state.max_model_regret < 1. and proposed_bound > self.config.state.max_model_regret').body[0];assert ast.dump(statement,include_attributes=False)==ast.dump(expected,include_attributes=False)
 threshold=c['configuration']['state']['max_model_regret'];rows=[]
 for case in ['physical_path_crossing','geometric_occlusion_reappearance']:
  for t in range(0,2000001,100000):
   f=R/case/(str(t)+'-audit.json');a=verify(f);eta=a['weighted_truncation_risk_upper'];proposed=a['proposed_model_regret_upper'];expected=threshold<1 and proposed>threshold
   assert expected==a['global_fallback_used'];assert len(a['components'])==1
   item=a['components'][0];assert (item['output_handle']==item['fallback_handle'])==expected
   rows.append({'case':case,'event_id':str(t),'original_risk_threshold':threshold,'eta_upper':eta,'proposed_bound_before_fallback':proposed,'proposed_bound_equals_eta_within_1e8':abs(proposed-eta)<1e-8,'fallback_guard_triggered':expected,'actual_reported_bound_after_selection':a['model_regret_upper'],'bound_increased_after_fallback':a['model_regret_upper']>proposed+1e-8,'action_search_steps':a['action_search_steps'],'audit_sha256':sha(f)})
 out={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'historical_execution_contract_sha256':sha(contract),'exact_historical_component_source':str(S),'component_source_sha256':sha(S),'fallback_guard_source_AST_sha256':hashlib.sha256(ast.dump(statement,include_attributes=False).encode()).hexdigest(),'original_threshold':threshold,'events':42,'guard_verified_all42':True,'fallback_events':sum(r['fallback_guard_triggered'] for r in rows),'bound_increased_after_fallback_events':sum(r['bound_increased_after_fallback'] for r in rows),'proposed_bound_equals_eta_events':sum(r['proposed_bound_equals_eta_within_1e8'] for r in rows),'zero_action_search_step_events':sum(r['action_search_steps']==0 for r in rows),'rows':rows,'source_config_model_budget_changed':False,'producer_rerun':False,'online_fix_proven':False,'physical_truth_quality_claim':False,'full_F_accepted':False,'scope':'historical two fixed synthetic streams; identifies existing policy/threshold behavior, not authorization to disable or tune it'}
 with (P/'historical-fallback-trigger-readback.json').open('x') as f:f.write(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:out[k] for k in ['events','guard_verified_all42','fallback_events','bound_increased_after_fallback_events','proposed_bound_equals_eta_events','zero_action_search_step_events','original_threshold','producer_rerun']}))
if __name__=='__main__':main()
