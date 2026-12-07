"""Byte/provenance audit of existing SPD models and actual teacher inputs.
No training, forward pass, teacher/replay execution, or source modification.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,tarfile
B=Path('/Volumes/Data/test/recover-before-fuse')
D=B/'local-workspace/transvision/docs/recover-before-fuse'
P=Path(__file__).resolve().parent
NUMERIC=B/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json'
NUMERIC_SHA='93e7e3849dfdce2814c9a22510575dade16efd7a2fd5c6569f5074f0e3550816'
SCORE_FILES=['learned_identity.py','forest_potentials.py','forest_row_context.py','forest_training.py','forest_tracking.py','prediction_features.py','tracking_v2.py']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not __import__('sys').flags.optimize
 out=a.output.absolute();assert out.is_relative_to(B) and not any(p.is_symlink() for p in (out,*out.parents));out.mkdir(exist_ok=False);proofs={};stats={}
 def pin(p,digest):
  p=Path(p);assert p.is_file() and sha(p)==digest,str(p);st=p.stat();proofs[str(p)]={'bytes':st.st_size,'sha256':digest};stats[str(p)]=(st.st_size,st.st_mtime_ns,st.st_ino);return p
 def read(p,digest=None):
  p=Path(p);pin(p,digest or sha(p));return json.loads(p.read_bytes())
 numeric=read(NUMERIC,NUMERIC_SHA);assert numeric['rows']==677744 and numeric['numeric_failed_rows']==0 and numeric['atol']==numeric['rtol']==1e-4 and numeric['full_independent_joint_attention_cross_source_temporal_motion_numerical_pass'] is True and numeric['all_46_original_paired_train_sequences_and_query_rows_accepted'] is True
 source_receipt=read(P/'original-production-source-full-readback.json');archive=pin(source_receipt['path'],source_receipt['registered_sha256']);assert source_receipt['stream_and_local_SHA_passed'] is True
 scoring={}
 with tarfile.open(archive) as tar:
  members=[m for m in tar if m.isfile()]
  for name in SCORE_FILES:
   relative='transvision/models/event_track_v2x/'+name;matches=[m for m in members if m.name==relative or m.name.endswith('/'+relative)];assert len(matches)==1
   raw=tar.extractfile(matches[0]).read();scoring[relative]={'member':matches[0].name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
 mainrows=[];models={}
 for index in numeric['seeds']:
  seed=index['seed'];assert seed in [1337,2027,3407]
  training=read(index['training_byte_proof'],index['training_byte_proof_sha256']);forward=read(index['prediction_byte_proof'],index['prediction_byte_proof_sha256']);completion=read(index['numeric_completion'],index['numeric_completion_sha256']);T=Path(index['training_byte_proof']).parent;F=Path(index['prediction_byte_proof']).parent
  for key,rec in training['artifacts'].items():p=pin(T/key,rec['sha256']);assert p.stat().st_size==rec['bytes']
  for key,rec in forward['artifacts'].items():p=pin(F/(key+'.jsonl' if key.startswith('predictions-') else key+'.json'),rec['sha256']);assert p.stat().st_size==rec['bytes']
  ck=read(T/'checkpoint',training['artifacts']['checkpoint']['sha256']);assert ck['dataset']=='spd' and ck['seed']==seed and ck['data_split']=='train' and ck['fixture'] is False and ck['labels_in_model_inputs'] is False and ck['validation_or_test_selection'] is False
  assert ck['model_sha256']==training['model_sha256'] and ck['weights']['sha256']==training['weights_sha256']==forward['weights_sha256']==completion['weights_sha256']
  assert training['frozen_nested_epoch_and_full_train_recipe_verified'] is True and training['two_head_training_and_producer_CPU_reference_gradient_report_bound'] is True
  assert ck['selected_epoch']==training['epochs']==index['epochs']
  assert completion['full_independent_numeric_pass'] is True and completion['no_Torch_or_production_NN_assignment_motion_imports'] is True and completion['numeric_failed_rows']==0
  assert completion['atol']==completion['rtol']==1e-4 and completion['rows']==forward['rows']==index['rows'] and len(completion['sequences'])==len(forward['sequence_counts'])==46
  assert {r['sequence_id']:r['rows'] for r in completion['sequences']}==forward['sequence_counts']
  pin(completion['unchanged_reference'],completion['unchanged_reference_sha256'])
  archive_members=[];weight_matches=[]
  with tarfile.open(T/'identity-training') as tar:
   for member in tar:
    assert member.isdir() or member.isfile()
    if member.isdir():continue
    raw=tar.extractfile(member).read();digest=hashlib.sha256(raw).hexdigest();archive_members.append({'member':member.name,'bytes':len(raw),'sha256':digest})
    if member.name.endswith('/seed-'+str(seed)+'/weights.pt'):assert digest==ck['weights']['sha256'];weight_matches.append(member.name)
  assert len(weight_matches)==1
  for name,actual in scoring.items():assert ck['source_sha256'][name]==actual['sha256']
  models[seed]={'checkpoint':ck,'training':training,'forward':forward,'numeric':completion,'index':index}
  mainrows.append({'seed':seed,'checkpoint_sha256':training['artifacts']['checkpoint']['sha256'],'model_sha256':ck['model_sha256'],'weights_sha256':ck['weights']['sha256'],'rows_previously_independently_accepted':completion['rows'],'sequences':46,'training_and_reference_forward_files_current_SHA_verified':True,'all7_scoring_source_files_match_original_production_source':True,'selection':ck['selection'],'selected_epoch':ck['selected_epoch'],'metadata_flags_preserved':{k:ck[k] for k in ['exact_joint_nll','local_partial_label_objective','paper_eligible','strict_pipeline_isolated_selection','calibration_guarantee']},'weights_archive_members_full_SHA_readback':archive_members,'new_training_or_numeric_forward_executed':False})
  print(json.dumps({'seed':seed,'existing_full_row_qualification_bound':True,'rows':completion['rows'],'new_numeric_execution':False}),flush=True)
 assert sum(r['rows_previously_independently_accepted'] for r in mainrows)==677744 and len({r['model_sha256'] for r in mainrows})==3
 teacher1337=read(P/'teacher1337-registered-metadata/receipt.json');assert teacher1337['task_id']=='da292c8e4a084b689f8b1daedbc42cbd' and teacher1337['all_46_sequences_7445_events_completed'] is True and teacher1337['failure'] is None
 package=pin(D/'teacher-a100-numeric-migration-20261026/inputs.tar','b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be')
 with tarfile.open(package) as tar:
  raw=tar.extractfile('input-manifest.json').read();assert hashlib.sha256(raw).hexdigest()=='28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04';mixed=json.loads(raw)
 source1337=read(P/'teacher1337-registered-metadata/exclusive-source-manifest.json');p1337=teacher1337['plan']
 assert source1337['original_source']==p1337['source'] and source1337['configuration']==p1337['configuration'] and source1337['bootstrap_sha256']=='c847e3bef79402d7f8cf755530091f3a25601e07e7295c910f8aaefab8c01359'
 assert not set(scoring)&(set(source1337['patches'])|set(source1337['source_replacements']))
 teacherplans={1337:p1337,3407:mixed['published_plan']};teacherrows=[]
 for seed,plan in teacherplans.items():
  model=models[seed];ck=model['checkpoint'];idx=model['index'];training=model['training'];forward=model['forward']
  assert plan['seed']==seed and plan['checkpoint']==training['artifacts']['checkpoint'] and plan['final_refit_model_sha256']==ck['model_sha256'] and plan['weights_archive']==training['artifacts']['identity-training']
  assert plan['numeric_reference_admission_sha256']==NUMERIC_SHA and plan['final_refit_training_byte_admission_sha256']==idx['training_byte_proof_sha256'] and plan['forward_full_byte_and_coverage_admission_sha256']==idx['prediction_byte_proof_sha256'] and plan['final_refit_NN_numeric_completion_sha256']==idx['numeric_completion_sha256']
  assert {r['key']:r for r in plan['forward_outputs']}=={k:v for k,v in forward['artifacts'].items() if k.startswith('predictions-')}
  for key in ['candidate_protocol','gate_distance_m','max_parent_gap_us','parent_limit','process_noise']:assert plan['configuration']['state'][key]==ck['row_protocol'][key]
  assert plan['configuration']['state']['prune_score']==ck['row_protocol']['minimum_raw_score']
  teacherrows.append({'seed':seed,'actual_plan_checkpoint_and_weights_match_original_qualified_final_refit':True,'final_model_sha256':ck['model_sha256'],'original_nested_model_sha256':plan.get('original_nested_model_sha256'),'numeric_reference_admission_sha256':NUMERIC_SHA,'all4_registered_forward_reference_objects_match':True,'all_original_model_context_and_gate_settings_match':True,'teacher_target_or_trajectory_acceptance_not_inferred':True})
 for producer,files in mixed['source_bindings']['expected_runtime_sources_by_producer'].items():
  for name,actual in scoring.items():assert files[name]==actual['sha256']
 for path,st in stats.items():
  now=Path(path).stat();assert (now.st_size,now.st_mtime_ns,now.st_ino)==st
 result={'at':datetime.datetime.now().astimezone().isoformat(),'scope':'Existing three SPD final-refit model and current1337/3407 teacher source/reference byte bridge only','seeds':mainrows,'actual_teacher_plans':teacherrows,'original_production_source_scoring_files':scoring,'foundation_files_SHA_readback':proofs,'qualified_existing_rows':677744,'both3407_teacher_producer_source_maps_match_all7_model_scoring_sources':True,'distinct_SPD_and_V2V_models_not_conflated':True,'new_training_model_load_forward_or_teacher_executed':False,'historical_intermediate_false_numeric_flags_not_overwritten':True,'paper_eligible_flags_not_overridden':True,'C_all_paths_complete':False,'teacher_full_independent_acceptance':False,'full_A_K_complete':False,'remaining':['Actual final teacher target,trajectory and factor verification','Complete2027 main forest and dependent teacher','Remaining replay path/source/cache applicability and protocol scope','Priority learning and all formal G/H/I/K experiments'],'live_tasks_changed':False,'source_data_deleted':False}
 save(out/'SPD-current-model-teacher-byte-bridge.json',result);print(json.dumps({'SPD_models_bound':3,'existing_independent_rows':677744,'actual_teacher_plan_bindings':2,'new_numeric_execution':False,'teacher_accepted':False}))
if __name__=='__main__':main()
