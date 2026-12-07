"""Exact source/model/cache binding for each real producer; no math acceptance."""
OLD='75f081a82a3a4d4eb115437c2e27e69c';NEW='832a23d19dec4ddab3aa07963e5f6b27'
def validate(native_plan,native_receipt,source_task,submitted_plan,bindings):
 assert source_task in (OLD,NEW)
 assert bindings['kind']=='exact_mixed_teacher_runtime_source_maps_v1'
 assert bindings['actual_prefix_before_and_after_native_plan_matched'] is True
 assert native_plan['source_sha256']==bindings['expected_runtime_sources_by_producer'][source_task]
 assert native_plan['fixture'] is native_receipt['fixture'] is False
 assert native_receipt['status']=='software_replay_completed'
 assert native_plan['configuration']==submitted_plan['configuration'] and native_plan['configuration']['allocation']=='teacher'
 model=native_plan['model_binding'];protocol=native_plan['protocol']
 assert protocol['dataset']==model['dataset']=='spd'
 assert protocol['split']==model['fit_split']=='train'
 assert model['seed']==submitted_plan['seed']==3407
 assert model['model_sha256']==submitted_plan['final_refit_model_sha256']
 assert model['checkpoint_sha256']==submitted_plan['checkpoint']['sha256']
 assert model['candidate_protocol']=='rbf-all-class-top64-v1'
 assert native_plan['cache_sha256']==submitted_plan['cache_manifest']['sha256']
 return {'source_task':source_task,'exact_source_model_cache_protocol_binding':True,'runtime_source_files':len(native_plan['source_sha256']),'independent_target_arithmetic_accepted':False,'full_teacher_accepted':False}
