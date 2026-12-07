"""One specifically authorized local generated-baseline/search-promotion control.
No source GT,9D conditional state,model forward or full sequence is executed.
"""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,sys,time,traceback
P=Path(__file__).resolve().parent
PYTHON='/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/native-loader-macos-venv/bin/python'
def ref(path):
 path=Path(path);b=path.read_bytes();return dict(path=str(path.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def read(pin):
 assert ref(pin['path'])==pin;return json.loads(Path(pin['path']).read_bytes())
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def save(path,value):
 with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def validate_authority(a,contract_SHA,entry_SHA):
 assert a['approved'] is True and a['direct_human_reply_received'] is True
 assert a['scope']=='F0080_full7_generated_baseline_and_search_promotion_control_once'
 assert a['execution_contract_SHA']==contract_SHA and a['entry_SHA']==entry_SHA
 assert a['attempts']==1 and a['sequence']=='0080' and a['seed']==1337 and a['event_ordinal']==10
 assert a['components']==7 and a['masked_component']==41
 assert a['search_budget']==256 and a['action_budget']==4096 and a['semantic_ATOL_RTOL']==[1e-8,1e-8]
 for key in ['baseline_generated_parity_required_before_control','common_legal_action_domain_retained','late_action_recovery_allowed','raw_support_residual_and_source_costs_retained','no_GT_model_9D_or_full_sequence_execution','no_new_CPU_RAM_thread_affinity_GPU_limits','existing_processes_and_failed_results_preserved']:assert a[key] is True
 assert a['automatic_retry'] is False

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);ap.add_argument('--authorization-sha256',required=True);args=ap.parse_args()
 assert ref(args.authorization)['sha256']==args.authorization_sha256
 contract_path=P/'execution-contract.json';contract_pin=ref(contract_path);authority=json.loads(args.authorization.read_bytes())
 validate_authority(authority,contract_pin['sha256'],ref(Path(__file__))['sha256'])
 out=P/'control-once';out.mkdir(exist_ok=False);wall=time.monotonic();cpu=time.process_time()
 save(out/'actual-start.json',dict(at=datetime.datetime.now().astimezone().isoformat(),PID=os.getpid(),entry=ref(Path(__file__)),contract=contract_pin,authorization=ref(args.authorization),automatic_retry=False))
 try:
  assert str(Path(sys.executable).absolute())==PYTHON
  contract=json.loads(contract_path.read_bytes())
  for pin in contract['code'].values():assert ref(pin['path'])==pin
  manifest=read(contract['input_manifest']);context=read(manifest['same_preallocation_context']);audit=read(manifest['original_full66_audit']);baseline_complete=read(contract['completed_original66_baseline'])
  assert baseline_complete['all66_selections396_candidate_labels18_features_and256_charged_steps_verified'] and baseline_complete['all7_final_action_roots_original_oracle_verified']
  read(baseline_complete['actual_exit']);read(baseline_complete['baseline_result'])
  objects={k:read(pin) for k,pin in manifest['snapshot_objects'].items()};assert len(objects)==79
  pins=read(contract['original_numeric_pins'])
  for pin in pins.values():assert ref(pin['path'])==pin
  trajectory=load('authorized_frozen_trajectory',pins['trajectory']['path']);numeric=trajectory.numeric;action=load('authorized_frozen_action',pins['action_capacity']['path'])
  generator=load('authorized_generated_search',contract['code']['generator']['path']);checker=load('separate_generated_trace_auditor',contract['code']['trace_auditor']['path']);mask_reader=load('separate_pinned_integer_mask',contract['code']['mask_reader']['path'])
  mask=read(contract['source_mask'])['mask'];first=context['first_allocation_context'];initial_meta=context['initial_search_witnesses'];live=sorted(map(int,initial_meta['components']))
  initial={c:objects[initial_meta['components'][str(c)]] for c in live};scopes={c:first['scope_by_component'][str(c)] for c in live};proposals={c:initial_meta['proposals'][str(c)] for c in live};bases={c:set(initial_meta['completion_bases'][str(c)]) for c in live};config=context['original_config']
  assert len(live)==7 and config['state']['expansion_budget']==256 and config['state']['paper_action_budget']==4096
  assert all(len(v['active'])==1 for v in initial.values());fallbacks={c:v['active'][0] for c,v in initial.items()}
  kwargs=dict(initial=initial,catalog=initial_meta['catalog'],scopes=scopes,proposals=proposals,completion_bases=bases,config=config,numeric=numeric)
  base=generator.run_search(**kwargs);assert len(base['trace'])==66 and base['charged_steps']==256
  maximum=0.
  for got,expected in zip(base['trace'],audit['allocation_trace']):
   assert got['component']==expected['component'] and got['charged_search_steps']==expected['charged_search_steps']
   candidate=next(v for v in expected['allocation_training']['candidates'] if v['component']==expected['component'])
   assert got['operation']==candidate['operation']
   assert got['before_sha256']==candidate['probe_witness']['before_sha256'] and got['after_sha256']==candidate['probe_witness']['after_sha256'],'generated baseline raw snapshots differ from original real trace'
   maximum=max(maximum,numeric.close(got['weighted_eta_before'],expected['weighted_eta_before']),numeric.close(got['eta_after'],expected['eta_after']))
  base_check=checker.verify_search(initial,initial_meta['catalog'],scopes,proposals,bases,config,numeric,trajectory,base)
  base_actions=generator.run_common_actions(base,scopes,fallbacks,config,numeric,action)
  for summary in audit['components']:
   c=summary['component'];got=base_actions['reports'][c]
   assert base['states'][c]['active']==sorted(v['handle'] for v in summary['active']) and base['states'][c]['frontier']==[v['handle'] for v in summary['frontier']]
   assert got['output_handle']==summary['output_handle'] and got['output_prefix_SHA']==summary['output_sha256']
   assert got['action_search_steps']==summary['decision']['action_search_steps'] and got['action_materialization_prefixes']==summary['decision']['action_materialization_prefixes']
   full=read(manifest['final_committed_prefixes'][str(c)])
   assert base_actions['states'][c]['prefixes']==full[:summary['prefix_nodes']]
  assert base_actions['total_prefix_nodes']==audit['total_prefix_nodes'] and base_actions['charged_action_search_steps']==audit['action_search_steps']
  save(out/'baseline-generated-search.json',base);save(out/'baseline-common-actions.json',base_actions)
  save(out/'baseline-generated-parity.json',dict(all66_raw_selected_before_after_snapshot_SHA_equal=True,original_396_candidate_features_targets_qualification=contract['completed_original66_baseline'],original7_final_output_handles_prefix_SHA_and_complete_prefix_rows_equal=True,independent_trace_readback=base_check,max_abs_error=maximum,ATOL=1e-8,RTOL=1e-8))
  control=generator.run_search(**kwargs,mask=mask)
  control_check=checker.verify_search(initial,initial_meta['catalog'],scopes,proposals,bases,config,numeric,trajectory,control,mask,mask_reader)
  actions=generator.run_common_actions(control,scopes,fallbacks,config,numeric,action)
  save(out/'control-generated-search.json',control);save(out/'control-common-actions.json',actions)
  comparisons={str(c):dict(same_identity_roots=base_actions['reports'][c]['roots']==actions['reports'][c]['roots'],same_parent_action=base_actions['reports'][c]['action']==actions['reports'][c]['action'],baseline_conditional_model_risk=base_actions['reports'][c]['conditional_risk'],control_conditional_model_risk=actions['reports'][c]['conditional_risk'],baseline_omitted_mass=base_actions['reports'][c]['eta_upper'],control_omitted_mass=actions['reports'][c]['eta_upper'],baseline_action_search_steps=base_actions['reports'][c]['action_search_steps'],control_action_search_steps=actions['reports'][c]['action_search_steps'],control_action_new_prefixes=actions['reports'][c]['action_materialization_prefixes'],control_action_old_class_permitted=mask_reader.compatible_search_prefix(mask,tuple(actions['reports'][c]['roots'])) if c==41 else None) for c in live}
  save(out/'result.json',dict(at=datetime.datetime.now().astimezone().isoformat(),kind='F0080_full7_generated_search_promotion_control_result_v1',contract=contract_pin,authorization=ref(args.authorization),baseline_parity=ref(out/'baseline-generated-parity.json'),control_independent_trace=control_check,comparisons=comparisons,search_steps=dict(baseline=base['charged_steps'],control=control['charged_steps'],control_unused=control['remaining']),action_steps=dict(baseline=base_actions['charged_action_search_steps'],control=actions['charged_action_search_steps']),shared_prefix_count=dict(baseline=base_actions['total_prefix_nodes'],control=actions['total_prefix_nodes']),raw_factor_support_and_residual_cuts_preserved=True,common_all_supported_legal_action_domain=True,late_action_recovery_allowed=True,GT_physical_quality_and9D_state_or_model_not_evaluated=True,formal_resource_or_full_F_H_I_K_A_K_claim=False,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu))
  save(out/'actual-exit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=0,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,automatic_retry=False));print(json.dumps(dict(output=str(out/'result.json'),exit_code=0)),flush=True)
 except BaseException as e:
  save(out/'failure.json',dict(at=datetime.datetime.now().astimezone().isoformat(),error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),automatic_retry=False,sources_and_current_tasks_preserved=True))
  save(out/'actual-exit.json',dict(at=datetime.datetime.now().astimezone().isoformat(),exit_code=1,wall_seconds=time.monotonic()-wall,CPU_seconds=time.process_time()-cpu,automatic_retry=False));raise
if __name__=='__main__':main()
