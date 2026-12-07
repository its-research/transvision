"""Source-only mask preparation. No numeric oracle, model or intervention imports."""
from pathlib import Path
import datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
SOURCE=P.parent/'F0080-same-preallocation-state-input-inventory-20261031'
def ref(p):
 p=Path(p);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def checked(pin):
 assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def main():
 spec=importlib.util.spec_from_file_location('prior_active_integer_source_only',P/'prior_active_search_mask.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 manifest_pin=ref(SOURCE/'complete66-source-input-manifest.json');assert manifest_pin['sha256']=='7e1ec70efbe91c3340c683582984f3ad8a2e5cf1141a371cfe47d0251077c0f6';manifest=checked(manifest_pin)
 previous=checked(manifest['prior_event_audit']);context=checked(manifest['same_preallocation_context'])
 prior=next(v for v in previous['components'] if v['component']==41)
 last=previous['allocation_trace'][-1]['allocation_training']['causal_search_context']
 current=context['first_allocation_context'];assert last['decision_us']<current['decision_us']
 initial=checked(manifest['snapshot_objects'][context['initial_search_witnesses']['components']['41']])
 current_audit=checked(manifest['original_full66_audit']);current_component=next(v for v in current_audit['components'] if v['component']==41)
 assert prior['nodes']==175 and initial['nodes']==188
 assert not current_component['merge_restart'] and current_component['predecessors']==[41]
 mask=m.make_mask(prior,initial,last['components']['41']['members'],current['components']['41']['members'])
 classifications=[]
 for row in initial['prefixes']:
  roots=m.parent_root_path(initial['prefixes'],row[0]);assert len(roots)==row[2]
  classifications.append(dict(source_handle=row[0],depth=row[2],compatible_with_a_prior_active_root_class=m.compatible_search_prefix(mask,roots)))
 assert len(classifications)==initial['prefix_count']==474
 # The function's inputs deliberately omit event10 summaries, selected roots and GT.
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_previous_active_search_mask_source_only_v1',source_manifest=manifest_pin,previous_event_audit=manifest['prior_event_audit'],common_preallocation_context=manifest['same_preallocation_context'],initial_component_snapshot=manifest['snapshot_objects'][context['initial_search_witnesses']['components']['41']],mask_constructor=ref(P/'prior_active_search_mask.py'),mask=mask,initial_existing_prefix_classifications=classifications,source_prefixes_classified=474,prior_active_classes=3,source_only_integer_parent_path_reconstruction=True,current_event_output_GT_weights_or_future_suffix_not_used_for_mask=True,new_numeric_search_action_or_model_or_GT_execution=False,control_effect_or_full_F_H_I_K_A_K_proven=False)
 with (P/'prior-active-mask-source-readback.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(dict(path=str(P/'prior-active-mask-source-readback.json'),prior_classes=3,existing_prefixes=474,counterfactual_executed=False)))
if __name__=='__main__':main()
