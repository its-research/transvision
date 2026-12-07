"""Original1993-frame one-way pose-source control; no matrix/tolerance/metric changes."""
import ast,datetime,hashlib,json,math,time,sys
from numbers import Real
from pathlib import Path
import numpy as np
from original_pose_attestation import OriginalPoseAttestor,CONTRACT
P=Path(__file__).resolve().parent
INPUT=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-official-test-vehicle-GT-native-identity-fix-v3-20261005/source-snapshot/v2v4real_inputs.py')
AUTHOR=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-vehicle-gt-calibration-raw-cache-code-v1-20261005/fixed-reference/rbf-vehicle-gt-oracle-pinned-20261005/transformation_utils.py')
WRAPPER=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def definitions(path,names,namespace):
 tree=ast.parse(path.read_bytes());nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names];assert {n.name for n in nodes}==set(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path)+'#unchanged-original-definitions','exec'),namespace);return {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in nodes}
def main():
 start=time.monotonic();assert sha(INPUT)=='fe1f93d037d40706936711a2be8c8f4d6446ebe2527ee1e2f11fb4835e7c9133' and sha(AUTHOR)=='09a5b0f3ce37a95d9d084de2edb5ea2c72263da0cbe965344416e0cb04a89741'
 tree=ast.parse(INPUT.read_bytes());constant=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='MATRIX_RIGID_ATOL' for t in n.targets));tolerance=ast.literal_eval(constant.value);assert tolerance==1e-5
 namespace={'np':np,'math':math,'Real':Real,'Any':object,'MATRIX_RIGID_ATOL':tolerance};ast_pins=definitions(INPUT,{'V2V4RealInputError','_vector','pose_to_world'},namespace)
 author={'np':np,'math':math};ast_pins.update(definitions(AUTHOR,{'x_to_world','x1_to_x2'},author));wrapper={'np':np,'math':math}
 # Original generic predicate is executed unchanged, including its original thresholds.
 tree=ast.parse(WRAPPER.read_bytes());functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
 needed={'numbers','rigid_transform'};assert needed<=set(functions)
 nodes=[functions[n] for n in ['numbers','rigid_transform']];exec(compile(ast.Module(body=nodes,type_ignores=[]),str(WRAPPER)+'#unchanged-predicate','exec'),wrapper)
 if '--preflight-only' in sys.argv:
  assert np.array_equal(wrapper['rigid_transform'](np.eye(4).tolist()),np.eye(4))
  rejected=0
  for bad in [[[1.,0.,0.,0.]]*3, np.diag([2.,1.,1.,1.]).tolist(), np.diag([float('nan'),1.,1.,1.]).tolist()]:
   try:wrapper['rigid_transform'](bad)
   except ValueError:rejected+=1
   else:raise AssertionError('bad rigid fixture accepted')
  out=P/'oneway-pose-corrected-entry-software-preflight.json';assert not out.exists();out.write_text(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'identity_fixture_passed':True,'invalid_fixture_rejections':rejected,'real_source_frames_executed':0,'source_functions_unchanged':True,'full_retry_executed':False},indent=2)+'\n');print(json.dumps({'software_preflight_passed':True,'real_source_frames_executed':0}));return
 pins=P/'source-pins.json';att=OriginalPoseAttestor(pins,sha(pins));frames=[];matrix_mismatch=0;max_error=0.;generic_reject=0;forward_error=0.
 for k,source in att.forward.items():
  raw=np.asarray(source['lidar_pose'],dtype=np.float64);original=namespace['pose_to_world'](raw);forward=np.asarray(source['source_to_world'],dtype=np.float64);assert np.array_equal(raw,original) and np.array_equal(original,forward)
  pose=att.require_record(att.records[k],contract=CONTRACT);native=author['x1_to_x2'](np.eye(4),original)
  error=float(np.max(np.abs(native-pose)));equal=np.array_equal(native,pose);matrix_mismatch+=int(not equal);max_error=max(max_error,error)
  orth=float(np.max(np.abs(forward[:3,:3].T@forward[:3,:3]-np.eye(3))));forward_error=max(forward_error,orth)
  rejected=False
  try:wrapper['rigid_transform'](att.records[k]['world_to_ego'])
  except ValueError:rejected=True;generic_reject+=1
  frames.append({'sequence_id':k[0],'frame_key':k[1],'ego_cav':att.records[k]['ego_cav'],'original_forward_values_unchanged':True,'native_author_inverse_exact':equal,'native_author_inverse_max_abs_error':error,'original_generic_gate_rejects':rejected})
 assert len(frames)==1993 and att.recheck_sources() and sha(INPUT)=='fe1f93d037d40706936711a2be8c8f4d6446ebe2527ee1e2f11fb4835e7c9133' and sha(AUTHOR)=='09a5b0f3ce37a95d9d084de2edb5ea2c72263da0cbe965344416e0cb04a89741'
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'original_input_source_sha256':sha(INPUT),'original_author_transform_sha256':sha(AUTHOR),'wrapper_sha256':sha(WRAPPER),'attestor_sha256':sha(P/'original_pose_attestation.py'),'source_pins_sha256':sha(pins),'original_source_definition_AST_SHA':ast_pins,'original_input_matrix_rigid_ATOL':tolerance,'frames':len(frames),'original_forward_values_unchanged_all_frames':True,'forward_orthogonality_max_abs_error':forward_error,'sidecar_vs_unchanged_author_inverse_nonexact_frames':matrix_mismatch,'sidecar_vs_unchanged_author_inverse_max_abs_error':max_error,'original_generic_rigid_gate_rejected_frames':generic_reject,'all_oneway_original_source_matrices_exact':matrix_mismatch==0,'original_generic_gate_modified':False,'original_input_gate_modified':False,'matrices_modified_or_orthogonalized':False,'numeric_state_factor_or_corner_tolerances_modified':False,'extra_float32_corner_roundtrip_negative_result_replaced':False,'native_converter_integrated':False,'native_metrics_executed':False,'full_native_G_K_accepted':False,'wall_seconds':time.monotonic()-start,'frame_rows':frames,'scope':'Qualifies source representation identity only if all literal sidecar inverses equal the unchanged fixed-author one-way transform. Does not claim generic rigid-matrix acceptance, corner roundtrip accuracy, complete prediction coverage or metric acceptance.'}
 out=P/'fixed-author-oneway-original-pose-corrected-once.json';assert not out.exists();out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['frame_rows','original_source_definition_AST_SHA']}))
if __name__=='__main__':main()
