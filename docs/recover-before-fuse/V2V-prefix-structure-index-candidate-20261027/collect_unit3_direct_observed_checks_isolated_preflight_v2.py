"""Accept only new fully recomputed reports with actual new exit0; never repairs old exits."""
import argparse,datetime,hashlib,importlib.util,json
from pathlib import Path
P=Path(__file__).resolve().parent;OUT=P/'unit3-direct-observed-checks-once'
COORDINATOR=P/'run_unit3_direct_observed_checks_isolated_preflight_v2.py';COORDINATOR_SHA='a5f436a9214e9399f8452ca8e5965be13fd88f88de9d47fa434c7406d62ff16a'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--observed-coordinator-exit-code',required=True,type=int);a=ap.parse_args();assert a.observed_coordinator_exit_code==0 and sha(COORDINATOR)==COORDINATOR_SHA
 assert not (OUT/'failure.json').exists() and not (OUT/'terminal-readback.json').exists()
 c=load('new_direct_unit3_coordinator_binding',COORDINATOR);original,data,q=c.inputs();summary=json.loads((OUT/'unit-summary.json').read_bytes());binding=json.loads((OUT/'binding.json').read_bytes());assert binding['entry_sha256']==COORDINATOR_SHA and binding['qualified_entry_sha256']==c.ENTRY_SHA and binding['resource_admission']['admitted']
 assert len(summary['source_preflights'])==2
 for pre in summary['source_preflights']:
  assert pre['actual_wait_returncode']==0 and pre['real_numeric_computation'] is False
  for pathkey,shakey in [('stdout_path','stdout_sha256'),('timing_path','timing_sha256')]:assert sha(Path(pre[pathkey]))==pre[shakey]
 assert summary['both_new_checks_observed_exit0'] and summary['six_checks_completed'] and summary['four_original_reports_reused'] and not summary['old_two_reports_reused'] and not summary['old_parent_exit_code_claimed'] and not summary['old_terminal_gate_modified']
 assert (summary['unit_index'],summary['seed'],summary['sequence_id'],summary['delay_us'],summary['events'],summary['factor_rows'])==(3,data['unit']['seed'],data['unit']['sequence_id'],data['unit']['delay_us'],198,25344)
 assert summary['database']=={'path':str(original.DB),'sha256':original.DB_SHA} and summary['qualification_readback_sha256']==q.PROOF_SHA
 reports={};files=[]
 for kind,row in summary['reports'].items():
  f=Path(row['path']);assert sha(f)==row['sha256'] and f.stat().st_size==row['bytes'];reports[kind]=json.loads(f.read_bytes());files.append({'kind':kind,**row})
  if kind in data['reports']:assert row==data['reports'][kind]
  else:
   assert f==OUT/kind/'result.json';code=json.loads((OUT/(kind+'-actual-exit.json')).read_bytes());started=json.loads((OUT/(kind+'-started.json')).read_bytes());assert code['actual_wait_returncode']==0 and code['pid']==started['pid'] and code==summary['actual_child_exit_records'][kind]
 assert set(reports)=={'raw','factors','structure','causal','fresh_state','conditional_action_search'}
 state=reports['fresh_state'];b=state['binding'];r=state['result'];assert b['database_sha256']==original.DB_SHA and b['entry_sha256']==c.ENTRY_SHA and b['qualification_readback_sha256']==q.PROOF_SHA and b['qualified_candidate_sha256']==q.CANDIDATE_SHA
 assert (r['states'],r['events'],r['predictions'])==(445762,198,61078) and r['atol']==r['rtol']==1e-8 and r['stored_states_and_chosen_outputs_checked']
 action=reports['conditional_action_search'];b=action['binding'];r=action['result'];assert b['entry_sha256']=='1098ffb148e906b8b26269b51e2622fcb891d2a1eed92fb25cfdf76246fd345f' and b['database_sha256']==original.DB_SHA and b['manifest_sha256']==data['original_manifest_sha256']
 assert r['events']==198 and r['atol']==r['rtol']==1e-8 and r['database_sha256']==original.DB_SHA
 for key in ['all_selected_actions_raw_support_legal','bounded_search_gap_and_shared_budget_verified','action_domain_not_restricted_to_retained_posterior','own_selected_state_export_verified']:assert r[key]
 assert r['capacity_undecided_counted_as_optimal'] is False
 helper=P/'verify_partial_report_index.py';assert sha(helper)=='c1f9d24ae1d4a5999c4a3f82be303c31bc0a395c56a84692f792a08c8d421c35';joiner=load('direct_observed_unit3_exact_partial_join',helper)
 case={k:summary[k] for k in ['seed','sequence_id','delay_us','database']}
 for kind,row in summary['reports'].items():case[kind]={'path':row['path'],'sha256':row['sha256']}
 index=OUT/'strict-single-case-index.json';assert not index.exists();index.write_text(json.dumps({'cases':[case],'scope':'new complete recomputed two checks and four original qualified checks; not old-exit inference'},indent=2)+'\n');joined=joiner.verify(index,sha(index));assert joined['counts']['cases']==1 and joined['counts']['events']==198 and joined['counts']['rows']==25344
 joinpath=OUT/'strict-single-case-join-readback.json';joinpath.write_text(json.dumps(joined,indent=2,allow_nan=False)+'\n')
 old_state=original.OUT/'fresh_state/result.json';old_result=json.loads(old_state.read_bytes())['result'];assert state['result']==old_result # comparison only, never substitutes for new computation/exit evidence
 for f in [COORDINATOR,Path(__file__),c.ENTRY,P/'full-unit0-control-terminal-readback.json',OUT/'binding.json',OUT/'unit-summary.json',OUT/'fresh_state-actual-exit.json',OUT/'conditional_action_search-actual-exit.json',OUT/'fresh_state.log',OUT/'conditional_action_search.log',index,joinpath,original.DB,old_state]:files.append({'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)})
 receipt={'at':datetime.datetime.now().astimezone().isoformat(),'unit_index':3,'observed_new_coordinator_exit_code':a.observed_coordinator_exit_code,'both_new_child_wait_exit_codes':0,'both_new_checks_independently_recomputed':True,'old_two_reports_used_as_acceptance_evidence':False,'old_state_result_used_for_extra_exact_comparison_only':True,'old_parent_exit_code_known_or_inferred':False,'old_terminal_receipt_created_or_modified':False,'isolated_source_preflight_actual_exit_codes':[0,0],'four_original_reports_reused':True,'all_six_reports_full_SHA_readback':True,'exact_complete_full81_per_case_join_passed':True,'states':445762,'events':198,'predictions':61078,'factor_rows':25344,'max_state_abs_error':state['result']['max_abs_error'],'state_wall_seconds':state['wall_seconds'],'state_CPU_seconds':state['CPU_seconds'],'action_wall_seconds':action['wall_seconds'],'full_SHA_readback':files,'original_checker_and_teacher_modified':False,'full81_accepted':False,'full_A_K_complete':False}
 (OUT/'terminal-readback.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in receipt.items() if k!='full_SHA_readback'}))
if __name__=='__main__':main()
