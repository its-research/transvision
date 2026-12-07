"""Collect the existing complete control only; never rerun its computation."""
import argparse,datetime,hashlib,json,subprocess
from pathlib import Path
P=Path(__file__).resolve().parent
ENTRY_SHA='ffc9e657f49990ad27377a78d523794aac29e47ea309e5d23ff55a9350d7b9c8'
CANDIDATE_SHA='323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865'
ORIGINAL_SHA='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'
GOLD_SHA='016be6ba1a9113ca27b4b38ac7369d0feeeabae4d5e1f6c1c4adffb86433e1d8'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('--observed-exit-code',type=int,required=True);args=a.parse_args();assert not __import__('sys').flags.optimize;assert args.observed_exit_code==0
 out=P/'full-unit0-control-terminal-readback.json';assert not out.exists()
 start=json.loads((P/'full-unit0-control-started.json').read_bytes());assert start['entry_sha256']==ENTRY_SHA and start['candidate_sha256']==CANDIDATE_SHA
 for line in subprocess.check_output(['ps','-axo','pid,command'],text=True).splitlines():
  row=line.split(None,1)
  assert not (len(row)==2 and row[0]==str(start['pid']) and 'run_full_unit0_control_once_resource_v2.py' in row[1]),'original control still alive; poll it, do not rerun'
 result_path=P/'full-unit0-control-once/result.json';report=json.loads(result_path.read_bytes());assert report['complete_control_passed'] and not report['full81_accepted'] and not report['original_live_checker_replaced'] and not report['formal_same_resource_speedup_proven'];binding=report['binding'];assert binding['candidate_sha256']==CANDIDATE_SHA and binding['original_sha256']==ORIGINAL_SHA and binding['reference_sha256']==GOLD_SHA
 prep=json.loads((P/'preparation.json').read_bytes());goldpath=Path(json.loads((P/'validation-readiness.json').read_bytes())['future_full_control']['reference']);assert sha(goldpath)==GOLD_SHA;gold=json.loads(goldpath.read_bytes());assert gold['six_declared_checks_completed'];rows={r['name']:r for r in gold['full_byte_SHA_readback']};ref=Path(rows['fresh_state']['path']);db=Path(rows['database']['path']);assert sha(ref)==rows['fresh_state']['sha256'];expected=json.loads(ref.read_bytes())['result'];result=report['result']
 for k in ['sequence','database_sha256','states','events','predictions','atol','rtol','stored_states_and_chosen_outputs_checked','identity_search_and_partition_bound_acceptance','paper_performance_complete']:assert result[k]==expected[k],k
 assert (result['states'],result['events'],result['predictions'])==(340873,147,17544) and result['atol']==result['rtol']==1e-8 and result['stored_states_and_chosen_outputs_checked']
 assert not result['identity_search_and_partition_bound_acceptance'] and not result['paper_performance_complete']
 assert sha(db)==rows['database']['sha256']==result['database_sha256']
 assert sha(P/'run_full_unit0_control_once_resource_v2.py')==ENTRY_SHA and sha(prep['candidate_source'])==CANDIDATE_SHA and sha(prep['original_source'])==ORIGINAL_SHA
 admission=json.loads((P/'parallel-full-control-resource-admission.json').read_bytes());assert admission['admitted'] and admission['swapout_delta']==0 and admission['swap_used_growth_bytes']==0;assert binding['resource_evidence']['parallel_admission']==admission;assert binding['resource_evidence']['threadpools']==admission['BLAS']
 assert all(i['threads']==1 for r in admission['BLAS'] for i in r['interfaces'])
 for row in admission['BLAS']:assert sha(row['path'])==row['sha256']
 assert json.loads((P/'full-unit0-control-once/binding.json').read_bytes())==binding
 files=[result_path,P/'full-unit0-control-once/binding.json',P/'full-unit0-control-once.log',P/'full-unit0-control-started.json',P/'parallel-full-control-resource-admission.json',P/'run_full_unit0_control_once_resource_v2.py',Path(prep['candidate_source']),Path(prep['original_source']),P/'blas_readonly.py',goldpath,ref,db]
 files.extend(Path(row['path']) for row in admission['BLAS'])
 records=[{'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)} for f in files]
 elapsed=result_path.stat().st_mtime-datetime.datetime.fromisoformat(start['at']).timestamp();assert elapsed>0
 receipt={'at':datetime.datetime.now().astimezone().isoformat(),'observed_supervisor_exit_code':args.observed_exit_code,'all_files_full_SHA_readback':records,'complete_unit0_fresh_state_control_passed':True,'counts_and_original_acceptance_result_fields_match':True,'states':result['states'],'events':result['events'],'predictions':result['predictions'],'candidate_max_abs_error':result['max_abs_error'],'original_max_abs_error':expected['max_abs_error'],'candidate_oracle_wall_seconds':report['wall_seconds'],'candidate_oracle_CPU_seconds':report['CPU_seconds'],'candidate_process_elapsed_start_record_to_result_mtime_seconds':elapsed,'original_recorded_state_entry_wall_seconds':gold['state_wall_seconds'],'original_recorded_state_entry_CPU_seconds':gold['state_CPU_seconds'],'observed_original_wall_over_candidate_elapsed_ratio':gold['state_wall_seconds']/elapsed,'timing_scope':'Different BLAS threading and concurrent host work; supervisory timing boundaries differ slightly. Not isolated same-resource comparison, not cache-only causal speedup, not formal paper cost.','candidate_sha256':CANDIDATE_SHA,'original_sha256':ORIGINAL_SHA,'entry_sha256':ENTRY_SHA,'independent_full_history_recomputation_and_ATOL_RTOL1e_8_preserved':True,'current_original_checker_replaced':False,'V2V_accepted_unit_count_increased':False,'full81_accepted':False,'full_A_K_complete':False}
 out.write_text(json.dumps(receipt,indent=2,allow_nan=False));return {'readback':str(out),'complete_scoped_control_passed':True,'states':result['states'],'events':result['events'],'predictions':result['predictions'],'full81_accepted':False}
if __name__=='__main__':print(json.dumps(main()))
