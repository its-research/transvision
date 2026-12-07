"""Read-only full-source GT geometry roundtrip diagnostic with unchanged author float32 functions. Not native metric/converter admission."""
from pathlib import Path
import ast,datetime,hashlib,importlib.util,json,math,sys,time,types
import numpy as np
from original_pose_attestation import OriginalPoseAttestor,CONTRACT
P=Path(__file__).resolve().parent
SOURCE=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-vehicle-coordinate-evaluator-code-v1-20261005/fixed-native-reference')
W=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py')
G=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-native-official-test-vehicle-GT-native-identity-fix-v3-20261005/official-test-union')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 import torch
 torch.set_num_threads(1)
 start=time.monotonic();pins=P/'source-pins.json';att=OriginalPoseAttestor(pins,sha(pins));binding=json.loads(Path(att.pins['binding_path']).read_bytes());assert sha(G/'manifest.json')==binding['GT_manifest_sha256'];gt=json.loads((G/'manifest.json').read_bytes());assert sha(G/'frames.jsonl')==gt['frames_sha256'];assert gt['oracle_corner_atol_m']==1e-4
 spec=importlib.util.spec_from_file_location('fixed_native_geometry_loader_roundtrip',W);loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader);evidence=loader.geometry_evidence(SOURCE);world,native=loader.load_geometry(SOURCE)
 # Exact same source function nodes, not reimplemented matrix projection.
 common={'np':np,'torch':torch}
 def definitions(path,names,namespace):
  tree=ast.parse(path.read_bytes());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert {n.name for n in nodes}==set(names);exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path)+'#unchanged-definitions','exec'),namespace);return {n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in nodes}
 ast_pins=definitions(SOURCE/'V2V4Real/opencood/utils/common_utils.py',['check_numpy_to_torch'],common);boxes={'np':np,'torch':torch,'common_utils':types.SimpleNamespace(**common)};ast_pins.update(definitions(SOURCE/'V2V4Real/opencood/utils/box_utils.py',['project_box3d'],boxes));project=boxes['project_box3d']
 bounds=gt['gt_range'];rows=[];max_corner=max_native_linear=max_native_yaw_raw=max_native_yaw_wrapped=0.;corner_exceed=roi_changes=objects=0;dtype_seen=set();negative_examples=[]
 with (G/'frames.jsonl').open() as f:
  for line in f:
   frame=json.loads(line);k=(frame['sequence_id'],frame['frame_key']);pose=att.require_record(att.records[k],contract=CONTRACT);forward=np.asarray(att.forward[k]['source_to_world'],dtype=np.float64);corners=np.asarray([o['corners_ego'] for o in frame['objects']],dtype=np.float64).reshape(-1,8,3);n=len(corners);objects+=n
   if n:
    moved=project(corners,forward);back=project(moved,pose);dtype_seen.update([str(moved.dtype),str(back.dtype)]);errors=np.max(np.abs(back-corners),axis=(1,2));max_corner=max(max_corner,float(errors.max()));corner_exceed+=int(np.sum(errors>gt['oracle_corner_atol_m']))
    def roi(x):return ((x[:,:,0]>=bounds[0])&(x[:,:,0]<=bounds[3])&(x[:,:,1]>=bounds[1])&(x[:,:,1]<=bounds[4])).all(axis=1)
    before_roi,after_roi=roi(corners),roi(back);changed=before_roi!=after_roi;roi_changes+=int(changed.sum());base_native=native(corners,False);back_native=native(back,False);assert base_native.shape==back_native.shape==(n,7) and np.isfinite(base_native).all() and np.isfinite(back_native).all();linear=float(np.max(np.abs(base_native[:,:6]-back_native[:,:6])));yaw_delta=base_native[:,6]-back_native[:,6];yaw_raw=float(np.max(np.abs(yaw_delta)));yaw_wrapped=float(np.max(np.abs((yaw_delta+math.pi)%(2*math.pi)-math.pi)));max_native_linear=max(max_native_linear,linear);max_native_yaw_raw=max(max_native_yaw_raw,yaw_raw);max_native_yaw_wrapped=max(max_native_yaw_wrapped,yaw_wrapped)
    for j in np.flatnonzero((errors>gt['oracle_corner_atol_m'])|changed)[:5]:
     if len(negative_examples)<32:negative_examples.append({'sequence_id':k[0],'frame_key':k[1],'track_id':frame['objects'][int(j)]['track_id'],'corner_max_abs_error_m':float(errors[j]),'ROI_before':bool(before_roi[j]),'ROI_after':bool(after_roi[j])})
    rows.append({'sequence_id':k[0],'frame_key':k[1],'objects':n,'corner_max_abs_error_m':float(errors.max()),'corner_objects_exceed_original_GT_oracle_ATOL':int(np.sum(errors>gt['oracle_corner_atol_m'])),'ROI_changes':int(changed.sum()),'native_hwlxyz_max_abs_error':linear,'native_yaw_raw_abs_error':yaw_raw,'native_yaw_wrapped_diagnostic_only':yaw_wrapped})
   else:rows.append({'sequence_id':k[0],'frame_key':k[1],'objects':0,'empty_frame_preserved':True})
 assert len(rows)==1993 and objects==gt['gt_objects']==31419 and dtype_seen=={'float32'} and att.recheck_sources() and sha(G/'frames.jsonl')==gt['frames_sha256'];assert loader.geometry_evidence(SOURCE)==evidence
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'attestor_sha256':sha(P/'original_pose_attestation.py'),'source_pins_sha256':sha(pins),'native_loader_sha256':sha(W),'fixed_author_source':evidence,'exact_function_AST_SHA':ast_pins,'GT_manifest_sha256':sha(G/'manifest.json'),'GT_frames_sha256':gt['frames_sha256'],'frames':1993,'objects':objects,'author_projection_dtype':sorted(dtype_seen),'original_GT_corner_oracle_ATOL_m':gt['oracle_corner_atol_m'],'max_corner_roundtrip_error_m':max_corner,'objects_exceed_original_GT_corner_ATOL':corner_exceed,'ROI_classification_changes':roi_changes,'max_native_hwlxyz_roundtrip_error':max_native_linear,'max_native_yaw_raw_roundtrip_error':max_native_yaw_raw,'max_native_yaw_wrapped_diagnostic_only':max_native_yaw_wrapped,'negative_examples':negative_examples,'frame_rows':rows,'wall_seconds':time.monotonic()-start,'matrices_orthogonalized_or_modified':False,'float32_source_replaced_with_float64':False,'original_generic_rigid_gate_changed':False,'numeric_state_or_factor_tolerances_changed':False,'native_tracking_metrics_executed':False,'candidate_converter_integrated':False,'full_native_input_or_G_K_accepted':False,'scope':'Existing GT corner forward/backward diagnostic through original supplied matrices and unchanged author functions. Not a claim of exact native box reproduction, whole RBF prediction conversion, tracking quality, or generic rigid-matrix acceptance. Preserve all finite-precision discrepancies.'}
 with (P/'fixed-author-GT-geometry-roundtrip-once.json').open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:result[k] for k in ['frames','objects','author_projection_dtype','max_corner_roundtrip_error_m','objects_exceed_original_GT_corner_ATOL','ROI_classification_changes','max_native_hwlxyz_roundtrip_error','max_native_yaw_raw_roundtrip_error','candidate_converter_integrated']}))
if __name__=='__main__':main()
