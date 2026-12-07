"""Collect only the new structure-index control, requiring actual persisted child exit0."""
import datetime,hashlib,importlib.util,json
from pathlib import Path
P=Path(__file__).resolve().parent;OUT=P/'full-unit0-control-once'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
def main():
 entry=P/'run_full_unit0_control_once.py';assert sha(entry)=='5bb763ec06c31a0a6db5e3948ccbbd8d6c7d7583f0a1e11d2b79d8466a65609d'
 assert not (OUT/'failure.json').exists()
 code=json.loads((OUT/'observed-child-exit-code.json').read_bytes());assert code['actual_wait_returncode']==0
 started=json.loads((OUT/'started.json').read_bytes());assert started['pid']==code['pid']
 spec=importlib.util.spec_from_file_location('control_readback',entry);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);db,ref,digest=m.pins();assert sha(db)==digest
 binding=json.loads((OUT/'binding.json').read_bytes());r=json.loads((OUT/'result.json').read_bytes());gold=json.loads(ref.read_bytes())['result']
 assert binding['candidate_sha256']==m.CANDIDATE_SHA and binding['entry_sha256']==sha(entry) and binding['reference_receipt_sha256']==m.GOLD_SHA
 admission=binding['resource_admission'];assert admission['admitted'] and admission['candidate_sha256']==m.CANDIDATE_SHA
 assert admission['before']['swapouts']==admission['after']['swapouts'] and admission['after']['swap_used_bytes']-admission['before']['swap_used_bytes']<=1048576
 assert r['complete_result_exact'] and r['result']==gold and r['result']['atol']==r['result']['rtol']==1e-8
 assert (r['result']['states'],r['result']['events'],r['result']['predictions'])==(340873,147,17544)
 controls=json.loads((P/'software-equivalence-result.json').read_bytes());assert controls['fresh_recomputations_byte_exact']==672 and controls['outputs_byte_exact']==14
 extra=json.loads((P/'cross-branch-and-slot-rejection-result.json').read_bytes());assert len(extra['rejected_by_original_and_candidate'])==3
 actual=json.loads((P/'actual-component317-structure-control-once.json').read_bytes());assert actual['prefixes_validated']==26206
 old=json.loads((P.parent/'V2V-fresh-state-query-cache-candidate-20261027/full-unit0-control-once/result.json').read_bytes());assert old['complete_control_passed'] and old['result']==gold
 paths=[entry,m.CANDIDATE,P/'prefix_validation_index.py',ref,db,m.GOLD,OUT/'result.json',OUT/'binding.json',OUT/'started.json',OUT/'observed-child-exit-code.json',OUT/'child.log',P/'software-equivalence-result.json',P/'cross-branch-and-slot-rejection-result.json',P/'actual-component317-structure-control-once.json',Path(__file__)]
 rows=[{'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)} for f in paths]
 result={'at':datetime.datetime.now().astimezone().isoformat(),'actual_wait_returncode':0,'complete_unit0_control_passed':True,'complete_result_exact_to_original':True,'states':340873,'events':147,'predictions':17544,'max_abs_error':r['result']['max_abs_error'],'candidate_sha256':m.CANDIDATE_SHA,'wall_seconds':r['wall_seconds'],'CPU_seconds':r['CPU_seconds'],'peak_RSS_bytes':r['peak_RSS_bytes'],'prior_query_cache_control_wall_seconds':old['wall_seconds'],'wall_ratio_under_different_load':old['wall_seconds']/r['wall_seconds'],'isolated_same_resource_speedup_proven':False,'original_numeric_and_outputs_AST_unchanged':True,'independent_original_observation_recomputation':True,'Gaussian_state_reuse':False,'full_byte_SHA_readback':rows,'original_checker_or_teacher_changed':False,'old_unit3_terminal_gate_bypassed':False,'unit3_terminal_status_unchanged':True,'formal_V2V_units_unchanged':3,'full81_accepted':False,'full_A_K_complete':False}
 out=P/'full-unit0-control-terminal-readback.json';assert not out.exists();out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='full_byte_SHA_readback'}))
if __name__=='__main__':main()
