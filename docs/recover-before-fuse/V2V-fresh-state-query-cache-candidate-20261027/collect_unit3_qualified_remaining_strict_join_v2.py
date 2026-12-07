"""Full SHA terminal readback for the separate V2V unit3 six-check composition; no experiment execution."""
import argparse,datetime,hashlib,importlib.util,json
from pathlib import Path
P=Path(__file__).resolve().parent
COORDINATOR_SHA='d6613a10686ae89e439388c08e564dcb9639465149b08b02d1fa7b3aa763872d'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--observed-exit-code',required=True,type=int);a=ap.parse_args();assert a.observed_exit_code==0
 path=P/'complete_unit3_remaining_once.py';assert sha(path)==COORDINATOR_SHA
 spec=importlib.util.spec_from_file_location('unit3_completed_binding',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 original=m.validate_inputs();out=m.OUT;receipt=out/'terminal-readback.json';assert not receipt.exists() and not (out/'failure.json').exists()
 summary_path=out/'unit-summary.json';summary=json.loads(summary_path.read_bytes());assert summary['six_checks_completed'] and summary['four_original_reports_reused'] and summary['fresh_state_qualified_query_cache']
 assert summary['database']['sha256']==m.DB_SHA and summary['events']==198 and summary['factor_rows']==25344
 assert summary['qualification_readback_sha256']==original['qualification_readback_sha256']
 assert set(summary['reports'])=={'raw','factors','structure','causal','fresh_state','conditional_action_search'}
 # Require the exact full81 per-case assertions as well, with only explicitly partial coverage.
 helper=P/'verify_partial_report_index.py';assert sha(helper)=='ef039168218afbaaaf6a673d680e5603b88fb84f1f43220830f3af9c43d3efb5'
 case={key:summary[key] for key in ['seed','sequence_id','delay_us','database']}
 for kind,row in summary['reports'].items():case[kind]={'path':row['path'],'sha256':row['sha256']}
 index_path=out/'strict-single-case-index.json';assert not index_path.exists()
 index_path.write_text(json.dumps({'cases':[case],'scope':'single unit3 complete six checks; full81 coverage not inferred'},indent=2)+'\n')
 spec=importlib.util.spec_from_file_location('exact_partial_join',helper);joiner=importlib.util.module_from_spec(spec);spec.loader.exec_module(joiner)
 joined=joiner.verify(index_path,sha(index_path));assert joined['counts']['cases']==1 and joined['counts']['events']==198 and joined['counts']['rows']==25344
 joined_path=out/'strict-single-case-join-readback.json';joined_path.write_text(json.dumps(joined,indent=2,allow_nan=False)+'\n')
 readback=[];reports={}
 for kind,row in summary['reports'].items():
  p=Path(row['path']);assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'];reports[kind]=json.loads(p.read_bytes());readback.append({'name':kind,**row})
  if kind in original['reports']:assert row==original['reports'][kind]
 state=reports['fresh_state'];b=state['binding'];r=state['result']
 assert b['database_sha256']==m.DB_SHA and b['entry_sha256']==m.ENTRY_SHA and b['qualification_readback_sha256']==original['qualification_readback_sha256']
 assert b['manifest_sha256']==original['original_manifest_sha256'] and b['qualified_candidate_sha256']=='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
 assert (r['states'],r['events'],r['predictions'])==(445762,198,61078) and r['sequence']==original['unit']['sequence_id'] and r['database_sha256']==m.DB_SHA
 assert r['atol']==r['rtol']==1e-8 and r['stored_states_and_chosen_outputs_checked']
 action=reports['conditional_action_search'];b=action['binding'];r=action['result']
 assert b['kind']=='conditional_action_search' and b['entry_sha256']=='1098ffb148e906b8b26269b51e2622fcb891d2a1eed92fb25cfdf76246fd345f'
 assert b['manifest_sha256']==original['original_manifest_sha256'] and b['database_sha256']==m.DB_SHA
 assert r['events']==198 and r['database_sha256']==m.DB_SHA and r['atol']==r['rtol']==1e-8
 for key in ['all_selected_actions_raw_support_legal','bounded_search_gap_and_shared_budget_verified','action_domain_not_restricted_to_retained_posterior','own_selected_state_export_verified']:assert r[key]
 assert r['capacity_undecided_counted_as_optimal'] is False
 for p in [summary_path,index_path,joined_path,helper,out/'binding.json',out/'fresh_state/binding.json',out/'conditional_action_search/binding.json',out/'fresh_state.log',out/'conditional_action_search.log',m.DB,path,m.ENTRY,P/'full-unit0-control-terminal-readback.json']:
  readback.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
 result={'at':datetime.datetime.now().astimezone().isoformat(),'unit_index':3,'observed_coordinator_exit_code':a.observed_exit_code,'all_six_reports_full_SHA_readback':True,'six_checks_completed':True,'exact_full81_per_case_assertions_passed':True,'strict_case_join_sha256':sha(joined_path),'four_original_checks_reused':True,'qualified_query_cache_state_recomputation':True,'states':445762,'events':198,'predictions':61078,'factor_rows':25344,'state_max_abs_error':state['result']['max_abs_error'],'state_wall_seconds':state['wall_seconds'],'state_CPU_seconds':state['CPU_seconds'],'action_capacity_undecided_component_decisions':action['result']['capacity_undecided_component_decisions'],'full_byte_SHA_readback':readback,'original_live_checker_signalled_or_replaced':False,'teacher_modified':False,'full81_accepted':False,'full_A_K_complete':False,'scientific_comparison_or_paper_performance_accepted':False}
 receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'six_checks_and_terminal_readback_passed':True,'unit_index':3,'receipt':str(receipt)}))
if __name__=='__main__':main()
