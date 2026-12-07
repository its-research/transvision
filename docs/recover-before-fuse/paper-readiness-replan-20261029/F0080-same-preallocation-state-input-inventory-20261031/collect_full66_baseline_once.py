"""Collect a real baseline exit and report; never rerun the numerical entry."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,math
P=Path(__file__).resolve().parent

def ref(p):p=Path(p);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
 out=P/'baseline-once';assert (out/'actual-exit.json').exists()
 e=json.loads((out/'actual-exit.json').read_bytes());assert e['exit_code']==0,'Original failure retained, no retry'
 start=json.loads((out/'actual-start.json').read_bytes());assert ref(P/'run_full66_baseline_once.py')==start['entry']
 assert ref(start['authorization']['path'])==start['authorization']
 spec=importlib.util.spec_from_file_location('baseline_authority_reader_only',P/'run_full66_baseline_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 a=json.loads(Path(start['authorization']['path']).read_bytes());m.validate_authority(a,start['entry']['sha256'])
 r=json.loads((out/'baseline-result.json').read_bytes());assert ref(P/'complete66-source-input-manifest.json')==r['input_manifest'] and r['input_manifest']['sha256']==m.INPUT_SHA
 assert ref(P/'baseline-original-oracle-pins.json')==r['original_oracles'] and r['original_oracles']['sha256']==m.PINS_SHA
 v=r['result'];assert (v['allocation_steps'],v['candidate_labels'],v['features_per_label'],v['independent_charged_search_steps'],v['components'])==(66,396,18,256,7)
 assert v['ATOL']==v['RTOL']==1e-8 and math.isfinite(v['max_abs_error']) and v['max_abs_error']>=0
 for key in ('original66_step_loop_and_tail_AST_unchanged','all_recorded_candidate_operations_features_targets_and_selected_prefixes_verified','all7_final_action_roots_verified_with_original_capacity_oracle','conditional9D_states_or_emitted_geometry_not_recomputed'):assert v[key] is True
 assert len(v['action_reports'])==7 and not r['new_counterfactual_or_GT_or_model_execution'] and not r['full_F_H_I_K_A_K_complete']
 inputs=json.loads((P/'complete66-source-input-manifest.json').read_bytes())
 for pin in inputs['snapshot_objects'].values():assert ref(pin['path'])==pin
 for pin in inputs['final_committed_prefixes'].values():assert ref(pin['path'])==pin
 for pin in json.loads((P/'baseline-original-oracle-pins.json').read_bytes()).values():assert ref(pin['path'])==pin
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_original66_preallocation_baseline_final_readback_v1',actual_start=ref(out/'actual-start.json'),actual_exit=ref(out/'actual-exit.json'),baseline_result=ref(out/'baseline-result.json'),authorization=start['authorization'],input_manifest=r['input_manifest'],original_oracles=r['original_oracles'],all79_snapshot_objects_and7_final_prefix_inputs_current_SHA=True,original_per_value_ATOL_RTOL=[1e-8,1e-8],factor_qualification_inherited_from_original0080_not_rerun=True,all66_selections396_candidate_labels18_features_and256_charged_steps_verified=True,all7_final_action_roots_original_oracle_verified=True,wall_seconds=e['wall_seconds'],CPU_seconds=e['CPU_seconds'],current_shared_machine_timing_not_formal_I_comparison=True,actual_search_off_or_GT_control_executed=False,full_F_H_I_K_A_K_accepted=False)
 with (P/'baseline-complete-readback.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(record))
if __name__=='__main__':main()
