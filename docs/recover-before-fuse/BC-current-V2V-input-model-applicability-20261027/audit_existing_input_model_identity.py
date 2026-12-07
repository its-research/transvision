"""Full byte/provenance bridge to existing accepted inputs/models; no numeric replay.
Do not convert cache/model foundations or source compatibility into full tracking.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,ast,datetime,hashlib,json
B=Path('/Volumes/Data/test/recover-before-fuse')
D=B/'local-workspace/transvision/docs/recover-before-fuse'
N=D/'v2v-native-training-3090-dependency-candidate-20261011'
M=D/'v2v-full-replay-inputs-20261011'
R=B/'V2V-independent-raw-context-inputs-20261023/packaged-runtime-admission-standalone-20261024'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not __import__('sys').flags.optimize
 out=a.output.absolute();assert out.is_relative_to(B) and not any(p.is_symlink() for p in (out,*out.parents));out.mkdir(exist_ok=False);proofs={}
 def read(p,expected=None):
  p=Path(p);h=sha(p)
  if expected is not None:assert h==expected,str(p)
  proofs[str(p)]={'bytes':p.stat().st_size,'sha256':h};return json.loads(p.read_bytes())
 motion=read(M/'motion-cache-digest-chain-current.json');arrayproof=read(M/'motion-cache-full-array-binding-current.json');covariance=read(M/'motion-model-covariance-independent-current.json');bridge=read(D/'V2V-9D-motion-contract-scope-current-20261011.json');CUDA=read(M/'native-three-seed-full-CUDA-qualification-current.json');reconciliation=read(N/'CPU-CUDA-checkpoint-binding-reconciliation-20261019.json')
 assert motion['all_six_registered_manifest_contract_model_and_payload_digest_maps_bound'] is True and arrayproof['all_six_full_motion_cache_array_bindings_verified'] is True
 assert CUDA['all_three_seeds_qualified'] is True and CUDA['qualified_rows']==CUDA['required_rows']==2364754 and reconciliation['same_checkpoint_identity_verified'] is True
 cohorts={(r['seed'],r['split']):r for r in motion['cohorts']};arrays={(r['seed'],r['split']):r for r in arrayproof['cohorts']};original_motion={(r['seed'],r['split']):r for r in bridge['cohorts']}
 assert set(cohorts)==set(arrays)==set(original_motion)=={(s,k) for s in (1337,2027,3407) for k in ('train','official_test')}
 for key,row in original_motion.items():
  for name,pin in row['evidence'].items():read(pin['path'],pin['sha256'])
 runtime_source=R/'runtime/transvision/models/event_track_v2x/forest_training_data.py'
 sourcebytes=runtime_source.read_bytes();fn=next(n for n in ast.parse(sourcebytes).body if isinstance(n,ast.FunctionDef) and n.name=='frozen_cache_identity');namespace={'json':json};exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'<exact-frozen-cache-identity-metadata-only>','exec'),namespace)
 source_function_proof={'path':str(runtime_source),'sha256':sha(runtime_source),'function_AST_sha256':hashlib.sha256(ast.dump(fn,include_attributes=False).encode()).hexdigest(),'only_metadata_identity_function_executed':True,'model_or_array_math_imported':False}
 units_path=B/'V2V-independent-raw-context-inputs-20261023/full81-original-execution-units-20261024/execution-units.json';units=read(units_path,'028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d')['units'];assert len(units)==81
 rows=[];file_records=[]
 for seed in (1337,2027,3407):
  qualification=read(N/f'seed{seed}-checkpoint-independent-qualification.json');compat=read(N/f'native{seed}-online-source-compatibility.json');upstream=read(N/f'native{seed}-train-test-upstream-compatibility.json')
  assert qualification['registered_bytes_and_full_forward_accepted'] is True and qualification['selection_and_full_refit_metadata_verified'] is True and qualification['numeric_failed_rows']==0 and qualification['sequence_count']==32 and qualification['atol']==qualification['rtol']==1e-4 and qualification['runtime']['exit_code']==0
  for name,pin in qualification['evidence'].items():read(N/name,pin)
  checkpoint_path=R/f'seed{seed}/checkpoint/checkpoint.json';ck=read(checkpoint_path,qualification['checkpoint_sha256']);weights=R/f'seed{seed}/checkpoint'/ck['weights']['path'];assert sha(weights)==ck['weights']['sha256']==qualification['weights_sha256'];proofs[str(weights)]={'bytes':weights.stat().st_size,'sha256':sha(weights)}
  assert ck['seed']==seed and ck['dataset']=='v2v4real' and ck['data_split']=='train' and ck['fixture'] is False and ck['labels_in_model_inputs'] is False and ck['validation_or_test_selection'] is False and ck['train_test_overlap_disclosed'] is True
  assert ck['native_class_scope']==['vehicle'] and ck['network_class_slot_mapping']=={'car':'vehicle'}
  assert compat['checkpoint_sha256']==qualification['checkpoint_sha256']==upstream['checkpoint_sha256']
  scoring=[]
  for source in compat['scoring_sources']:
   actual=R/'runtime'/source['path'];pin=source['checkpoint_source_sha256'];assert sha(actual)==pin==source['working_source_sha256']==ck['source_sha256'][source['path']]
   scoring.append({'path':str(actual),'sha256':pin});proofs[str(actual)]={'bytes':actual.stat().st_size,'sha256':pin}
  assert len(scoring)==7
  cuda=next(x for x in CUDA['seeds'] if x['seed']==seed);cuda_readback=read(cuda['readback_path'],cuda['readback_sha256']);receipt=cuda_readback['receipt'];assert cuda_readback['independent_numeric_accepted'] is True and cuda_readback['complete_support_rehashed'] is True and cuda_readback['receipt_sha256']==cuda['receipt_sha256']
  assert receipt['failed_rows']==0 and receipt['full_real_row_CUDA_numeric_pass'] is True and receipt['atol']==receipt['rtol']==1e-4
  assert qualification['checkpoint_sha256'] in receipt['input_sha256'].values() and qualification['weights_sha256'] in receipt['input_sha256'].values()
  assert qualification['rows']==cuda['rows']==cohorts[seed,'train']['payloads']*0+arrays[seed,'train']['detections']
  root=R/f'seed{seed}/cache';manifest=read(root/'manifest.json',cohorts[seed,'official_test']['cache_manifest_sha256']);producer=manifest['producer'];assert manifest['dataset']=='v2v4real' and manifest['split']=='official_test' and manifest['fixture'] is False and manifest['gt_in_cache'] is False
  assert producer['evaluation_class']==producer['calibration_evaluation_class']=='vehicle' and producer['prediction_class_mapping']==ck['network_class_slot_mapping'] and producer['native_label_source']=='params.vehicles_except_exact_obj_type_Pedestrian' and producer['fit_split']=='train'
  assert producer['motion_contract_sha256']==cohorts[seed,'official_test']['motion_contract_sha256']
  up=next(x for x in upstream['splits'] if x['split']=='official_test');assert up['manifest_sha256']==cohorts[seed,'official_test']['cache_manifest_sha256'] and up['all_metadata_bytes_verified'] is True and up['frozen_upstream_identity_matches_checkpoint'] is True
  identity_input={};empty_frames=0;count=0
  for i,frame in enumerate(manifest['frames']):
   for kind in ('metadata','arrays'):
    pin=frame[kind];relative=Path(pin['path']);assert not relative.is_absolute() and '..' not in relative.parts
    p=root/relative;assert p.is_file() and not p.is_symlink() and p.stat().st_size==pin['bytes'] and sha(p)==pin['sha256'];file_records.append({'seed':seed,'kind':kind,'path':str(p),'bytes':pin['bytes'],'sha256':pin['sha256']})
   metadata=(root/frame['metadata']['path']).read_text();identity_input[i]=(None,metadata);count+=frame['detections'];empty_frames+=frame['detections']==0
  identity=namespace['frozen_cache_identity'](SimpleNamespace(index=identity_input));assert identity==ck['frozen_cache_identity']
  assert len(manifest['frames'])==manifest['frame_count']==arrays[seed,'official_test']['frames']==3986 and count==manifest['detection_count']==arrays[seed,'official_test']['detections']
  selected=[u for u in units if u['seed']==seed];assert len(selected)==27 and {u['delay_us'] for u in selected}=={0,100000,200000} and len({u['sequence_id'] for u in selected})==9
  for unit in selected:assert unit['checkpoint_sha256']==qualification['checkpoint_sha256'] and unit['cache_manifest_sha256']==cohorts[seed,'official_test']['cache_manifest_sha256']
  fullrows=qualification['rows'];rows.append({'seed':seed,'checkpoint_sha256':qualification['checkpoint_sha256'],'weights_sha256':qualification['weights_sha256'],'model_sha256':ck['model_sha256'],'full_training_numeric_rows_previously_accepted':fullrows,'training_sequences':32,'CPU_and_CUDA_acceptance_current_checkpoint_bound':True,'current_official_test_cache_manifest_sha256':cohorts[seed,'official_test']['cache_manifest_sha256'],'test_frames_full_metadata_and_array_SHA_readback':len(manifest['frames']),'test_detection_rows':count,'empty_frames_preserved':empty_frames,'current_frozen_cache_identity_matches_checkpoint':True,'scoring_sources':scoring,'original_execution_units_bound':27,'test_in_selection':False,'known_official_split_content_overlap_disclosed':True,'selection_metadata':{k:ck[k] for k in ('selection','selected_epoch','exact_joint_nll','local_partial_label_objective','paper_eligible','strict_pipeline_isolated_selection')},'no_new_training_requirement_inferred_from_metadata_flags':True,'full_replay_branch_action_output_accepted':False})
  print(json.dumps({'seed':seed,'frames_byte_verified':len(manifest['frames']),'model_identity_bound':True,'numeric_reexecuted':False}),flush=True)
 # Detect source/receipt changes during this audit; payload identity was checked against the manifest above.
 for path,pin in proofs.items():assert sha(path)==pin['sha256']
 save(out/'full-cache-file-SHA-readback.json',{'files':file_records,'count':len(file_records),'numeric_arrays_recomputed':False})
 result={'at':datetime.datetime.now().astimezone().isoformat(),'scope':'V2V existing qualified motion/model provenance to current original official_test replay inputs; no new fitting or inference','seeds':rows,'foundation_evidence_full_SHA_readback':proofs,'metadata_identity_function':source_function_proof,'current_cache_files_full_SHA_count':len(file_records),'motion_model_fitting_or_training_or_numeric_forward_reexecuted':False,'known_train_test_overlap_disclosed':True,'physical_session_independence_new_gate_added':False,'original_tolerances_unchanged':True,'historical_1CPU_2GiB_checker_settings_not_reapplied_to112':True,'C_SPD_applicability_audited_by_this_record':False,'B_or_C_fully_complete':False,'full81_replay_accepted':False,'paper_eligibility_flag_not_overridden':True,'full_A_K_complete':False,'new_remaining_boundary':'Complete actual runtime/replay resource, causal branch-state/action/output acceptance and all81 units; production _predict candidate must retain its separate actual source identity and full numerical gate','teacher_or_production_task_changed':False,'source_data_deleted':False}
 save(out/'current-input-model-applicability-readback.json',result);print(json.dumps({'source_and_cache_identity_bridge_passed':True,'seeds':3,'bound_original_units':81,'files_full_SHA':len(file_records),'new_numeric_execution':False,'full81_accepted':False}))
if __name__=='__main__':main()
