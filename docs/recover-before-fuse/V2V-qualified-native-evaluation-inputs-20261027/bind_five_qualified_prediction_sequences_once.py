"""Incremental input identity/clock/class binding only. Native 9-sequence and original rigid-pose gates stay mandatory; no metric execution."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,sqlite3
D=Path(__file__).resolve().parent.parent;P=Path(__file__).resolve().parent;B=Path('/Volumes/Data/test/recover-before-fuse')
Q=D/'V2V-fresh-state-query-cache-candidate-20261027';INDEX=Path('/Volumes/Data/test/recover-before-fuse/V2V-first-five-complete-case-readback-20261027T2158/five-complete-case-index.json');INDEX_SHA='5c22ad05be85f21d210ecf7d70adc8bd8f29caf96a9d69d3180ea64159df502d'
S=B/'artifacts/v2v4real-native-official-test-evaluation-sidecars-20261011';G=B/'artifacts/v2v4real-native-official-test-vehicle-GT-native-identity-fix-v3-20261005/official-test-union';W=B/'local-workspace/transvision/tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main():
 assert sha(INDEX)==INDEX_SHA;helper=Q/'verify_partial_report_index.py';assert sha(helper)=='ef039168218afbaaaf6a673d680e5603b88fb84f1f43220830f3af9c43d3efb5';joined=load('qualified_partial_case_join',helper).verify(INDEX,INDEX_SHA);assert joined['counts']['cases']==5 and joined['counts']['events']==783 and joined['counts']['rows']==81275
 binding=json.loads((S/'binding.json').read_bytes());assert binding['frames']==1993 and not binding['test_used_for_selection']
 for row in binding['sidecars'].values():assert sha(row['path'])==row['sha256']
 assert sha(G/'manifest.json')==binding['GT_manifest_sha256'];gt=json.loads((G/'manifest.json').read_bytes());assert gt['full_official_split_verified'] and gt['evaluation_class']=='vehicle' and gt['evaluation_protocol']=='v2v4real-official-benchmark-vehicle-v1';assert sha(G/'frames.jsonl')==gt['frames_sha256'];projection=Path(binding['projection']['path']);assert sha(projection)==binding['projection']['sha256']
 def index(path):
  rows={}
  with Path(path).open() as f:
   for line in f:
    row=json.loads(line);key=(row['sequence_id'],row['frame_key']);assert key not in rows;rows[key]=row
  assert len(rows)==1993;return rows
 mappings=index(S/'frame_mapping.jsonl');poses=index(S/'world_to_ego.jsonl');gt_rows={}
 with (G/'frames.jsonl').open() as f:
  for line in f:
   row=json.loads(line);key=(row['sequence_id'],row['frame_key']);assert key not in gt_rows;gt_rows[key]={'ego_cav':row['ego_cav'],'frame_ordinal':row['frame_ordinal'],'objects':len(row['objects'])}
 assert set(mappings)==set(poses)==set(gt_rows) and len(gt_rows)==1993
 ego={}
 with projection.open() as f:
  for line in f:
   row=json.loads(line)
   if row['is_ego']:
    key=(row['sequence_id'],row['frame_key']);assert key not in ego;ego[key]=row
 assert set(ego)==set(mappings)
 native=load('unchanged_native_evaluator_input_gate',W);assert sum(native.SEQUENCES.values())==1993;pose_status={};rejections=[]
 for key,row in poses.items():
  m=mappings[key];g=gt_rows[key];assert row['ego_cav']==m['ego_cav']==g['ego_cav']==str(ego[key]['cav_id']);assert row['box_reference_timestamp_us']==m['box_reference_timestamp_us'];assert m['native_sequence_id']==binding['scene_to_native_sequence'][key[0]] and m['native_frame_index']==m['frame_ordinal']==g['frame_ordinal']==ego[key]['frame_ordinal']
  try:native.rigid_transform(row['world_to_ego'])
  except ValueError as error:pose_status[key]=False;rejections.append({'sequence_id':key[0],'frame_key':key[1],'reason':str(error)})
  else:pose_status[key]=True
 out=P/'qualified-five-frame-bindings-once';out.mkdir(exist_ok=False);cases=[];frame_records=[];idx=json.loads(INDEX.read_bytes());total_predictions=0
 for case in idx['cases']:
  sid=case['sequence_id'];assert case['seed']==1337 and case['delay_us']==0;database=Path(case['database']['path']);predictions=database.parent/'predictions.jsonl';plan_path=database.parent/'plan.json';plan=json.loads(plan_path.read_bytes());model=plan['model_binding'];assert model['nominal_schedule_binding']['projection_sha256']==binding['projection']['sha256'];assert model['evaluation_protocol']=='v2v4real-official-benchmark-vehicle-v1' and model['evaluation_class']==model['calibration_evaluation_class']=='vehicle' and model['native_label_source']=='params.vehicles_except_exact_obj_type_Pedestrian' and model['prediction_class_mapping']=={'car':'vehicle'}
  fresh=json.loads(Path(case['fresh_state']['path']).read_bytes())['result'];db=sqlite3.connect(database.as_uri()+'?mode=ro&immutable=1',uri=True);cursor=db.execute('SELECT ordinal,prediction FROM events ORDER BY ordinal');h=hashlib.sha256();records=[];classes={};count=0;empty=0
  with predictions.open('rb') as f:
   for ordinal,line in enumerate(f):
    h.update(line);saved=cursor.fetchone();assert saved is not None and saved[0]==ordinal and bytes(saved[1])==line.rstrip(b'\r\n');p=json.loads(line);assert p['sequence_id']==sid and p['coordinate_frame']=='world' and p['state_layout']=='gravity_xyz_length_width_height_yaw_vxy';key=(sid,p['frame_id']);assert key in mappings;mapping=mappings[key];assert mapping['prediction_frame_id']==p['frame_id'] and mapping['box_reference_timestamp_us']==p['box_reference_timestamp_us'] and mapping['frame_ordinal']==ordinal
    n=len(p['predictions']);count+=n;empty+=int(n==0)
    for box in p['predictions']:classes[box['class_label']]=classes.get(box['class_label'],0)+1
    records.append({'seed':1337,'delay_us':0,'sequence_id':sid,'frame_key':p['frame_id'],'frame_ordinal':ordinal,'native_sequence_id':mapping['native_sequence_id'],'native_frame_index':mapping['native_frame_index'],'ego_cav':mapping['ego_cav'],'box_reference_timestamp_us':p['box_reference_timestamp_us'],'decision_timestamp_us':p['decision_timestamp_us'],'objects':n,'prediction_line_sha256':hashlib.sha256(line).hexdigest(),'original_pose_passes_unchanged_native_rigid_check':pose_status[key]})
  assert cursor.fetchone() is None;db.close();expected_keys={k for k in mappings if k[0]==sid};assert {(r['sequence_id'],r['frame_key']) for r in records}==expected_keys and len(records)==fresh['events'] and count==fresh['predictions'];assert len(records)==native.SEQUENCES[binding['scene_to_native_sequence'][sid]];frame_records.extend(records);total_predictions+=count
  cases.append({'seed':1337,'delay_us':0,'sequence_id':sid,'native_sequence_id':binding['scene_to_native_sequence'][sid],'database':case['database'],'predictions':{'path':str(predictions),'bytes':predictions.stat().st_size,'sha256':h.hexdigest()},'plan':{'path':str(plan_path),'sha256':sha(plan_path)},'frames':len(records),'empty_frames_retained':empty,'predictions_count':count,'class_label_counts':classes,'evaluation_prediction_mapping':{'car':'vehicle'},'bicycle_pedestrian_native_exclusion_explicit':True,'source_vehicle_binding_verified':True,'prediction_bytes_equal_accepted_SQLite':True,'strict_pose_rejected_frames':sum(not r['original_pose_passes_unchanged_native_rigid_check'] for r in records)})
 framefile=out/'frame-bindings.jsonl'
 with framefile.open('x') as f:
  for row in frame_records:f.write(json.dumps(row,separators=(',',':'))+'\n')
 assert sha(INDEX)==INDEX_SHA
 result={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':sha(__file__),'exact_six_check_case_join':joined,'official_sidecar_binding':{'path':str(S/'binding.json'),'sha256':sha(S/'binding.json')},'sidecar_file_bindings':binding['sidecars'],'GT_manifest':{'path':str(G/'manifest.json'),'sha256':sha(G/'manifest.json')},'GT_frames_sha256':gt['frames_sha256'],'projection':binding['projection'],'unchanged_native_wrapper_sha256':sha(W),'frames_file':{'path':str(framefile),'bytes':framefile.stat().st_size,'sha256':sha(framefile)},'qualified_cases':cases,'qualified_prediction_frames':783,'qualified_predictions':total_predictions,'required_frames_per_full_seed_delay_cohort':1993,'supplied_native_sequences':5,'required_native_sequences':9,'original_pose_check_rejections_all1993':rejections,'original_pose_check_rejections_supplied783':sum(c['strict_pose_rejected_frames'] for c in cases),'original_pose_tolerance_changed':False,'official_sequence_ID_mapping_inferred_from_lengths':False,'duplicate_prediction_or_database_files_created':False,'test_inputs_used_to_select_model_or_budget':False,'failed_author_oneway_pose_control_retried':False,'native_metric_engine_executed':False,'full_native_input_admission_passed':False,'full_G_or_K_accepted':False,'remaining':['four other independently accepted sequences for seed1337/delay0, and complete other seed/delay cohorts','strict original-matrix native conversion admission; do not silently orthogonalize or relax rigid_transform','full1993-frame converted prediction/GT and independent native metric readback','retain GT identity/ROI and train/test overlap provenance boundaries']}
 (out/'evaluation-input-identity-and-gaps.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'bound_frames':783,'predictions':total_predictions,'native_sequences':5,'strict_pose_rejections_supplied783':result['original_pose_check_rejections_supplied783'],'strict_pose_rejections_all1993':len(rejections),'native_metrics_executed':False,'full_native_admission':False}))
if __name__=='__main__':main()
