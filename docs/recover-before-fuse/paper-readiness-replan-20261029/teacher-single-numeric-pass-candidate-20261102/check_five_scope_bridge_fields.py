"""Synthetic cross-scope rejection controls only; no source/real-cohort qualification."""
import copy
import hashlib
import json
from pathlib import Path
import single_pass_five_scope_bridge as bridge

selected = dict(sequence_id='0087', database={'sha256':'a'*64}, source_task='producer',
                archive_sha256='b'*64, expected_events=20, expected_labels=17307)
context = dict(sequence=selected, expected_observations=261)
reference = dict(checkpoint_sha256='c'*64)
checked = dict(sequence_id='0087', database_sha256='a'*64, source_task='producer',
               events=20, labels=17307, common_factor_reference=reference, factor_rows=261)
values = dict(runtime_raw_cache203_context={'rows':261}, causal={'observations':261})
report = dict(archive_sha256='b'*64,
    single_pass_targets={'protocol_report':{'result':{'trajectory_report':{'observations':261,'trajectory_flag':True}}}},
    native_streams=dict(all_original_streams_and_commit_chains_verified=True,
        database_sha256='a'*64,events=20,labels=17307),
    source_provenance=dict(exact_source_model_cache_protocol_binding=True,source_task='producer'),
    priority_training_admitted=False,full46_teacher_accepted=False)

def run(r,c,v):
    return bridge.validate_cross_scope_fields(r,c,v,context,reference,['trajectory_flag'])

assert run(report, checked, values)
cases = [
 ('checked',('sequence_id',),'0000'),
 ('checked',('database_sha256',),'d'*64),
 ('checked',('source_task',),'other'),
 ('checked',('events',),19), ('checked',('labels',),17306),
 ('checked',('factor_rows',),260),
 ('checked',('common_factor_reference',),{}),
 ('report',('archive_sha256',),'e'*64),
 ('report',('native_streams','database_sha256'),'e'*64),
 ('report',('native_streams','events'),19),
 ('report',('native_streams','labels'),17306),
 ('report',('native_streams','all_original_streams_and_commit_chains_verified'),False),
 ('report',('source_provenance','source_task'),'other'),
 ('report',('source_provenance','exact_source_model_cache_protocol_binding'),False),
 ('report',('priority_training_admitted',),True),
 ('report',('full46_teacher_accepted',),True),
 ('report',('single_pass_targets','protocol_report','result','trajectory_report','trajectory_flag'),False),
 ('values',('causal','observations'),260),
 ('values',('runtime_raw_cache203_context','rows'),260),
]
passed=[]
for group,path,value in cases:
    objects=copy.deepcopy(dict(report=report,checked=checked,values=values))
    current=objects[group]
    for key in path[:-1]:current=current[key]
    current[path[-1]]=value
    try:run(objects['report'],objects['checked'],objects['values'])
    except AssertionError:passed.append(group+'.'+'.'.join(path))
    else:raise AssertionError('accepted tampering: '+group+'.'+'.'.join(path))
out=dict(bridge_SHA256=hashlib.sha256(Path(bridge.__file__).read_bytes()).hexdigest(),
    synthetic_positive_passed=True,negative_controls=passed,negative_controls_passed=len(passed),
    actual_five_report_or_source_readers_called=False,actual_numeric_or_models_executed=False,
    actual_cohort_or_native_runtime_qualified=False,task_mutation=False)
with Path('controls.json').open('x') as f:json.dump(out,f,indent=2)
print(json.dumps(out))
