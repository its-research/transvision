"""Final full byte readback of the once-authorized local control; no rerun."""
from pathlib import Path
import datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
def ref(path):
 path=Path(path);b=path.read_bytes();return dict(path=str(path.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(pin):
 assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def main():
 out=P/'control-once';end=json.loads((out/'actual-exit.json').read_bytes());assert end['exit_code']==0,'failure preserved;no retry'
 begin=json.loads((out/'actual-start.json').read_bytes());assert begin['entry']==ref(P/'run_control_once.py')
 contract=read(begin['contract']);authority=read(begin['authorization'])
 spec=importlib.util.spec_from_file_location('control_authority_only',P/'run_control_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.validate_authority(authority,begin['contract']['sha256'],begin['entry']['sha256'])
 for pin in contract['code'].values():assert ref(pin['path'])==pin
 manifest=read(contract['input_manifest']);prior=read(contract['completed_original66_baseline']);assert prior['all66_selections396_candidate_labels18_features_and256_charged_steps_verified']
 for pin in manifest['snapshot_objects'].values():assert ref(pin['path'])==pin
 for pin in read(contract['original_numeric_pins']).values():assert ref(pin['path'])==pin
 result=json.loads((out/'result.json').read_bytes());assert result['contract']==begin['contract'] and result['authorization']==begin['authorization']
 parity=read(result['baseline_parity']);assert parity['all66_raw_selected_before_after_snapshot_SHA_equal'] and parity['original7_final_output_handles_prefix_SHA_and_complete_prefix_rows_equal'] and parity['ATOL']==parity['RTOL']==1e-8
 checked=result['control_independent_trace'];assert checked['components']==7 and checked['original_raw_operation_verifier_used'] and checked['all_original_raw_support_cuts_independently_verified'] and checked['independent_integer_mask_and_no_renormalization'] and checked['ATOL']==checked['RTOL']==1e-8
 assert result['search_steps']['baseline']==256 and result['search_steps']['control']+result['search_steps']['control_unused']==256
 assert set(result['comparisons'])=={'14','17','24','25','33','37','41'}
 assert result['common_all_supported_legal_action_domain'] and result['late_action_recovery_allowed'] and result['GT_physical_quality_and9D_state_or_model_not_evaluated'] and not result['formal_resource_or_full_F_H_I_K_A_K_claim']
 paths=['actual-start.json','actual-exit.json','baseline-generated-search.json','baseline-common-actions.json','baseline-generated-parity.json','control-generated-search.json','control-common-actions.json','result.json']
 files={name:ref(out/name) for name in paths}
 for name in ['baseline-generated-search.json','control-generated-search.json']:
  v=json.loads((out/name).read_bytes())
  for key,obj in v['objects'].items():assert hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==key
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_full7_generated_search_control_final_byte_readback_v1',execution_contract=begin['contract'],authorization=begin['authorization'],all8_actual_output_files_full_SHA=files,actual_exit_code=0,complete66_generated_baseline_raw_SHA_parity=True,control_full7_shared_budget_and_independent_trace_verified=True,unchanged_common_all_supported_action_domain=True,all79_original_snapshot_and_original_oracle_current_SHA=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor1e4_qualification_inherited_only=True,wall_seconds=end['wall_seconds'],CPU_seconds=end['CPU_seconds'],result_comparisons=result['comparisons'],real_GT_or9D_or_model_evaluation_executed=False,formal_same_resource_cost_or_full_F_H_I_K_A_K_accepted=False,collector=ref(Path(__file__)))
 with (P/'complete-control-readback.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(path=str(P/'complete-control-readback.json'),passed=True,full_A_K_complete=False)))
if __name__=='__main__':main()
