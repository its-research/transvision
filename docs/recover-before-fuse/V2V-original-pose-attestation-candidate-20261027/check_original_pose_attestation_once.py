"""Read-only source-attestation controls; native evaluator and strict rigid gate are unchanged."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json,math
import numpy as np
from original_pose_attestation import OriginalPoseAttestor,CONTRACT,INVERSE_IDENTITY_ATOL
P=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 pins=P/'source-pins.json';a=OriginalPoseAttestor(pins,sha(pins));W=P.parent.parent.parent.parent/'tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py'
 # Resolve the repository directly; no modified or imported producer/model modules.
 W=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py');s=importlib.util.spec_from_file_location('native_rigid_gate_unchanged_for_attestation_control',W);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);wrapper_sha=sha(W);strict_rejected=0
 for row in a.records.values():
  got=a.require_record(row,contract=CONTRACT);assert np.array_equal(got,np.asarray(row['world_to_ego'],dtype=np.float64))
  try:m.rigid_transform(row['world_to_ego'])
  except ValueError:strict_rejected+=1
 first=next(iter(a.records.values()));variants=[]
 x=copy.deepcopy(first);x['world_to_ego'][0][3]=math.nextafter(x['world_to_ego'][0][3],math.inf);variants.append(('one_ULP_translation_change',x,CONTRACT))
 x=copy.deepcopy(first);x['world_to_ego']=np.eye(4).tolist();variants.append(('unattested_proper_identity',x,CONTRACT))
 x=copy.deepcopy(first);x['world_to_ego']=np.asarray(x['world_to_ego']).T.tolist();variants.append(('transposed_original_matrix',x,CONTRACT))
 x=copy.deepcopy(first);x['box_reference_timestamp_us']+=1;variants.append(('changed_clock',x,CONTRACT))
 x=copy.deepcopy(first);x['ego_cav']='wrong';variants.append(('changed_ego',x,CONTRACT))
 x=copy.deepcopy(first);x['sequence_id']='unknown';variants.append(('unknown_source_sequence',x,CONTRACT))
 x=copy.deepcopy(first);x['world_to_ego'][0][0]=float('nan');variants.append(('nonfinite_matrix',x,CONTRACT))
 variants.append(('contract_not_explicit',copy.deepcopy(first),'generic_rigid_transform'))
 x=copy.deepcopy(first);x['extra']='unbound';variants.append(('extra_unbound_field',x,CONTRACT))
 rejected=[]
 for name,row,contract in variants:
  try:a.require_record(row,contract=contract)
  except (ValueError,TypeError):rejected.append(name)
  else:raise AssertionError(name)
 assert len(rejected)==9 and strict_rejected==354 and a.recheck_sources() and sha(W)==wrapper_sha
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'candidate_source_sha256':sha(P/'original_pose_attestation.py'),'source_pins_sha256':sha(pins),'original_source_bindings':a.source_bindings,'records':1993,'all_returned_matrix_values_exact':True,'inverse_identity_ATOL':INVERSE_IDENTITY_ATOL,'inverse_identity_max_abs_error':a.inverse_identity_max_abs_error,'original_forward_rotation_orthogonality_max_abs_error':a.source_rotation_orthogonality_max_abs_error,'unchanged_generic_native_rigid_rejected_records':strict_rejected,'negative_cases_rejected':rejected,'native_wrapper_sha256_before_after':wrapper_sha,'native_wrapper_or_generic_rigid_function_modified':False,'matrix_values_changed_or_orthogonalized':False,'generic_rigid_admission_granted':False,'native_evaluator_conversion_integrated':False,'native_metrics_executed':False,'complete_native_input_admitted':False,'source_attestation_is_not_full_native_or_paper_acceptance':True,'scope':'Candidate exact-source inverse attestation of known supplied matrix bytes. It intentionally does not assert that original matrices pass the generic orthonormal-rigid predicate. Any converter integration requires an explicitly named protocol/source contract, original fixed geometry control and complete cohort qualification.'}
 with (P/'source-attestation-controls-once.json').open('x') as f:f.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:result[k] for k in ['records','all_returned_matrix_values_exact','inverse_identity_max_abs_error','unchanged_generic_native_rigid_rejected_records','negative_cases_rejected','native_evaluator_conversion_integrated','complete_native_input_admitted']}))
if __name__=='__main__':main()
