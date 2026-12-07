"""Only source and full output byte readback; never rerun a state function."""
from pathlib import Path
import datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
def ref(path):
 p=Path(path);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(pin):
 assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def main():
 out=P/'state-pair-once';begin=json.loads((out/'actual-start.json').read_bytes());end=json.loads((out/'actual-exit.json').read_bytes());assert end['exit_code']==0,'failed attempt preserved; no retry'
 contract=read(begin['contract']);authority=read(begin['authorization']);assert begin['entry']==ref(P/'run_selected_state_pair_once.py')
 spec=importlib.util.spec_from_file_location('state_pair_authority_reader',P/'run_selected_state_pair_once.py');entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry);entry.validate_authority(authority,begin['contract']['sha256'],begin['entry']['sha256'])
 for pin in contract['code'].values():assert ref(pin['path'])==pin
 inputs=read(contract['source_inputs'])
 for key in ['staged_database','fresh_oracle','baseline_actions','control_actions','qualified_control_receipt','qualified_complete_sequence_receipt']:assert ref(inputs[key]['path'])==inputs[key]
 result=json.loads((out/'result.json').read_bytes());assert result['contract']==begin['contract'] and result['authorization']==begin['authorization']
 baseline=read(result['baseline_parity']);assert baseline['all_original_event10_predictions_passed'] and baseline['ATOL']==baseline['RTOL']==1e-8
 assert result['original_fresh_history_and_output_functions_used'] and result['original_ATOL_RTOL']==[1e-8,1e-8]
 assert not result['new_search_model_or_GT_execution'] and not result['GT_quality_full_online_or_formal_resource_or_F_H_I_K_A_K_acceptance']
 names=['actual-start.json','actual-exit.json','baseline-original-output-parity.json','baseline-selected-outputs.json','control-selected-outputs.json','result.json'];files={name:ref(out/name) for name in names}
 record=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_selected9D_pair_full_output_SHA_readback_v1',all6_output_files_full_SHA=files,contract=begin['contract'],authorization=begin['authorization'],baseline_original_all7_outputs_within1e8=True,staged_original_cell_database_and_oracle_current_SHA=True,comparison=result['comparison'],wall_seconds=end['wall_seconds'],CPU_seconds=end['CPU_seconds'],full_F_H_I_K_A_K_accepted=False,new_model_GT_or_search=False,collector=ref(__file__))
 with (P/'complete-selected-state-pair-readback.json').open('x') as f:json.dump(record,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(passed=True,path=str(P/'complete-selected-state-pair-readback.json'))))
if __name__=='__main__':main()
