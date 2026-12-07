"""Source-bound0080->current0057 predecessor gate; no network or task mutation."""
from pathlib import Path
import argparse,copy,datetime,hashlib,importlib.util,json
HERE=Path(__file__).resolve().parent
P=HERE.parent
SOURCE='da292c8e4a084b689f8b1daedbc42cbd'
EXPECTED_CONTAINER='ac39da6cd35858f158341df16995bfd9d9815f576cf3dd7ef34eba82da9295ee'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def validate(proof,observation,approval,series,report,contract_sha):
 assert approval['approved'] is approval['direct_human_reply_received'] is True
 assert approval['question_item_id']=='call_80083b7264664a1fb8fc942845addc25/0'
 assert approval['answer']=='批准0080结束及准入后首次执行一次'
 assert approval['sequence']=='0057' and approval['seed']==1337 and approval['events']==183 and approval['factor_rows']==5525
 assert approval['source_task']==SOURCE and approval['stage_count']==approval['source_preflight_count']==approval['execution_count']==1
 assert approval['semantic_ATOL_RTOL']==[1e-8,1e-8] and approval['factor_ATOL_RTOL']==[1e-4,1e-4]
 assert approval['existing_tasks_modified'] is approval['source_deletion'] is approval['automatic_retry'] is False
 assert approval['predecessor0080_terminal_and_complete_preservation_required'] is True and approval['fresh112_resource_admission_required'] is True
 assert approval['new_CPU_RAM_thread_affinity_or_GPU_limits'] is False
 assert series['approved'] and series['direct_human_message_received'] and series['actual_human_message']=='该系列任务全部批准'
 assert series['source_task']==SOURCE and '0057' in series['remaining_sequences']
 assert series['keep_existing_predecessor_terminal_and_preservation_conditions'] and series['actual_readiness_resource_and_full_source_contracts_required_before_each_attempt']
 assert series['semantic_ATOL_RTOL']==[1e-8,1e-8] and series['factor_ATOL_RTOL']==[1e-4,1e-4]
 assert series['per_sequence_original_wall_and_work_budgets_preserved']
 assert series['current_sources_and_models_only'] and series['no_new_CPU_RAM_thread_affinity_or_GPU_limits'] and series['no_GPU_disable'] and series['new_failure_no_automatic_retry']
 slot=next(s for s in series['slots'] if s['sequence']=='0057')
 assert slot['attempt_slot']=='teacher1337/0057/current-planned-complete-independent-attempt'
 assert slot['events']==183 and slot['factor_rows']==5525 and slot['source_task']==SOURCE and slot['seed']==1337
 assert slot['already_running_do_not_duplicate'] is False and slot['frozen_input_model_budget_and_tolerances_required'] and slot['complete_source_SHA_before_staging_required']
 assert slot['max_next_attempt_count']==slot['source_staging_count']==slot['source_preflight_count']==slot['execution_count']==1
 assert slot['existing_individual_grants_alias_same_slot_not_additional_attempts'] and slot['automatic_retry_after_new_failure'] is False
 assert observation['container_identity']['Id']==EXPECTED_CONTAINER
 state=observation['state'];assert state['Status']=='exited' and state['Running'] is False and state['ExitCode']==0
 assert proof['sequence']=='0080' and proof['seed']==1337 and proof['events']==145 and proof['factor_rows']==3218
 assert proof['actual_container_exit_code']==proof['actual_SSH_exit_code']==0
 assert proof['contract_SHA']==contract_sha
 for key in ['all_small_outputs_and_source_SHA_read_back','source_gzip_full_SHA_reread_on112','registered_original_archive_size_SHA_refreshed','all7_original_source_members_current_SHA_reread','original_six_numeric_oracles_passed','source_preserved']:assert proof[key] is True
 assert proof['semantic_ATOL_RTOL']==[1e-8,1e-8] and proof['factor_ATOL_RTOL']==[1e-4,1e-4]
 assert proof['automatic_retry'] is proof['full46_accepted'] is False
 assert proof['original_factor_report']['rows']==3218 and proof['original_factor_report']['atol']==proof['original_factor_report']['rtol']==1e-4
 assert report['unchanged_six_oracles_complete'] and report['sequence_id']=='0080' and report['seed']==1337 and report['task_id']==SOURCE
 assert report['contract_sha256']==contract_sha
 assert report['numeric']['targets']['events']==145 and report['numeric']['causal']['observations']==3218
 return dict(predecessor_success_and_preservation_verified=True,next_sequence='0057',same_first_attempt_slot=True,fresh112_resources_still_required=True,stage_permitted_without_fresh_resources=False,handoff_admitted=False,new_numeric_run_started=False)
def verify_current_binding(ready):
 for pin in [v for v in ready.values() if isinstance(v,dict) and 'path' in v]:
  p=Path(pin['path']);assert p.stat().st_size==pin['bytes'] and sha(p)==pin['sha256']
 old=json.loads(Path(ready['original_next_contract']['path']).read_bytes());new=json.loads(Path(ready['current_next_contract']['path']).read_bytes());a=copy.deepcopy(old);b=copy.deepcopy(new);a.pop('runner');b.pop('runner')
 # Only two already-corrected descriptive fields differ in this unused0057 contract.
 # Bind the corrected description to actual storage metadata and original human scope.
 assert old['scope']=='Preparation only: original0057 145events,3218factor rows, six frozen independent oracles; semantic1e-8/factor1e-4. No staging or numerical authority inferred.'
 assert new['scope']=='Preparation only: original0057 183events,5525factor rows, six frozen independent oracles; semantic1e-8/factor1e-4. Authority derives from separately recorded human series approval; all predecessor/source/resource gates remain.'
 base=Path(ready['current_next_contract']['path']).parent
 values={}
 for key in ['source_preparation','storage']:
  pin=new['metadata'][key];path=base/pin['name'];assert path.stat().st_size==pin['bytes'] and sha(path)==pin['sha256'];values[key]=json.loads(path.read_bytes())
 assert values['source_preparation']['events']==183 and values['source_preparation']['expected_factor_rows_not_executed']==5525
 assert values['storage']['witnesses']==21653 and len(values['storage']['tables'])==514
 old_text='Prior0030Mac and0032Linux exact-byte controls for unchanged reader;0057 must independently reread all22175 own witnesses and444 typed tables before numerical checks.'
 new_text='Prior0030Mac and0032Linux exact-byte controls for unchanged reader;0057 must independently reread all21653 own witnesses and514 typed tables before numerical checks.'
 assert old['verification_source_chain']['transport_proofs_scope']==old_text and new['verification_source_chain']['transport_proofs_scope']==new_text
 a['scope']=b['scope'];a['verification_source_chain']['transport_proofs_scope']=b['verification_source_chain']['transport_proofs_scope']
 assert a==b
 s=Path(ready['original_next_runner']['path']).read_text()
 s=s.replace("assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==7221600256","assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==contract['original_database']['bytes']")
 s=s.replace("assert report['output_bytes']==sealed['decoded_bytes']==1620738048","assert report['output_bytes']==sealed['decoded_bytes']==contract['resources']['expected_decoded_scratch_bytes']")
 s=s.replace('max_scratch_bytes=2 * 1024**3',"max_scratch_bytes=contract['resources']['scratch_identity_max_bytes']")
 assert s==Path(ready['current_next_runner']['path']).read_text()
 assert old['resources']['scratch_identity_max_bytes']==new['resources']['scratch_identity_max_bytes']==2*1024**3
 current=json.loads(Path(ready['current_preparation']['path']).read_bytes());assert current['sequence']=='0057' and current['stage_or_execution_attempts']==0 and current['same_once_slot_no_additional_authority']
 for key in ['contract','manifest','controller','collector']:
  pin=current[key];assert sha(pin['path'])==pin['sha256'] and Path(pin['path']).stat().st_size==pin['bytes']
 assert not list(Path(current['controller']['path']).parent.glob('*-local-once-request.json'))
 return current
def verify_predecessor_source_bridge(ready):
 approval=json.loads(Path(ready['original_conditional_human_approval']['path']).read_bytes())
 original=approval['predecessor0080_contract'];assert sha(original['path'])==original['sha256']
 old=json.loads(Path(original['path']).read_bytes());new=json.loads(Path(ready['predecessor_contract']['path']).read_bytes())
 a=copy.deepcopy(old);b=copy.deepcopy(new);a.pop('runner');b.pop('runner');assert a==b
 text=Path(ready['original_predecessor_runner']['path']).read_text()
 text=text.replace("assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==7221600256","assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==contract['original_database']['bytes']")
 text=text.replace("assert report['output_bytes']==sealed['decoded_bytes']==1620738048","assert report['output_bytes']==sealed['decoded_bytes']==contract['resources']['expected_decoded_scratch_bytes']")
 text=text.replace('max_scratch_bytes=2 * 1024**3',"max_scratch_bytes=contract['resources']['scratch_identity_max_bytes']")
 assert text==Path(ready['current_predecessor_runner']['path']).read_text()
 assert new['sequence_id']=='0080' and new['expected_events']==145 and new['expected_factor_rows']==3218
 assert old['resources']['scratch_identity_max_bytes']==new['resources']['scratch_identity_max_bytes']==2*1024**3
 return dict(original0080grant_same_single_slot_current_three_metadata_guards_only=True,numeric_functions_changed=False)

def main():
 if __import__('sys').flags.optimize:raise RuntimeError('enabled evidence assertions required')
 ap=argparse.ArgumentParser();ap.add_argument('--collection',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
 ready=json.loads((HERE/'readiness.json').read_bytes());assert sha(__file__)==ready['entry']['sha256'];current=verify_current_binding(ready)
 verify_predecessor_source_bridge(ready)
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),remote_calls=0,task_mutations=0,current_next_preparation=ready['current_preparation'],current_metadata_revision_same_once_slot=True,handoff_admitted=False)
 proof_path=args.collection/'first0080-complete-source-target-factor-readback.json'
 if not proof_path.is_file():result.update(state='predecessor_complete_receipt_absent_wait',stage_permitted_without_fresh_resources=False)
 else:
  raw=json.loads((args.collection/'SSH-observation.json').read_bytes());assert raw['actual_SSH_exit_code']==0;observation=json.loads(raw['stdout']);proof=json.loads(proof_path.read_bytes())
  report_path=Path(proof['target_report']);assert report_path.resolve().is_relative_to((args.collection/'readback').resolve()) and sha(report_path)==proof['target_report_SHA']
  pins=json.loads((args.collection/'all-small-files-SHA-readback.json').read_bytes())
  for name,pin in pins.items():
   rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts;p=args.collection/'readback'/rel
   assert p.stat().st_size==pin['bytes'] and sha(p)==pin['sha256']
  report=json.loads(report_path.read_bytes());result.update(validate(proof,observation,json.loads(Path(ready['original_conditional_human_approval']['path']).read_bytes()),json.loads(Path(ready['series_human_approval']['path']).read_bytes()),report,ready['predecessor_contract']['sha256']))
  post=Path(ready['original_postconditions']['path']);spec=importlib.util.spec_from_file_location('original_full_teacher_postconditions',post);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  result['original_full_postconditions']=module.original_postconditions(report['numeric']);result['state']='predecessor_passed_current0057_binding_verified_fresh_resources_required'
 out=args.output.absolute();assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not any(p.is_symlink() for p in [out,*out.parents])
 with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result))
if __name__=='__main__':main()
