"""Derive current queue prose from SHA-bound observations; no experiment calls."""
from pathlib import Path
import copy,datetime,hashlib,json
P=Path(__file__).resolve().parent

def ref(path):
 path=Path(path);b=path.read_bytes()
 return dict(path=str(path.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def read_pin(pin):
 assert ref(pin['path'])==pin
 return json.loads(Path(pin['path']).read_bytes())

def details(operating):
 assert operating['scope_packages']==list('ABCDEFGHIJK') and not operating['goal_complete']
 snap=operating['current_snapshot'];t=snap['teacher1337'];u=snap['teacher3407'];out={}
 current=t['sequence0080_current_first_attempt']
 if current['status']=='running_first_authorized_full_attempt':
  record=read_pin(t['current0080_actual_production_progress'])
  assert record['container_ID']==current['container_ID'] and record['PID']==current['PID']
  phase=record['last_actual_progress'];assert phase['total_events']==current['events']
  assert phase['stage']=='independent_teacher_full_search_trajectory'
  out['teacher1337_remaining36']=('0080轨迹最新实际回调'+str(phase['completed_events'])+'/'+str(phase['total_events'])+'，回调时间'+record['last_progress_BJT']+'；观察'+record['observed_at']+'。原尝试仍运行，CPU增长不代替事件回调。完整六项/因子/来源/模型终态收集及同源汇合通过后，再按同一次批准槽位和新鲜112资源接续0057；当前完整teacher资格'+str(t['full_sequences'])+'/46。')
 active_attempt=t.get('current_active_sequence_attempt',{})
 if active_attempt.get('sequence')!='0080' and active_attempt.get('sequence'):
  sid=active_attempt['sequence'];pin=active_attempt['phase_evidence'];read_pin(pin)
  out['teacher1337_remaining36']=(sid+'首次完整尝试当前阶段='+active_attempt['phase']+'，阶段观察时间'+active_attempt['observed_at']+'；当前阶段证据为'+pin['path']+'。下载/暂存、预检、数值运行和完整六项/原因子/来源收集分别验收；只有原完整终态与同源模型汇合通过才增加资格。当前完整teacher '+str(t['full_sequences'])+'/46，剩'+str(t['remaining'])+'序列；原输入/预算及1e-8/1e-4保持。')
 if active_attempt.get('sequence')=='0048':
  out['teacher1337_first0048_and0016_complete_once']=out['teacher1337_remaining36']+' 本项只覆盖0048→0016串行接续：0048原完整六项/原因子/来源与同源汇合通过、112重新资源准入后才可启动0016；失败不自动重试。'
 if active_attempt.get('sequence')=='0016':
  predecessor=read_pin(active_attempt['predecessor_original_full_collection'])
  assert predecessor['sequence']=='0048' and predecessor['original_six_numeric_oracles_passed'] and predecessor['factor_rows']==2672
  assert predecessor['all7_original_source_members_current_SHA_reread']
  out['teacher1337_first0048_and0016_complete_once']='0048原153事件六项、2672因子及完整来源收集和同源汇合已通过，现按同一次已授权串行槽位接续0016。'+out['teacher1337_remaining36']+' 0016仍须原143事件、3469因子完整终态及同源收集，不能以暂存或预检替代数值验收。'
 storage=t['local_storage_series_current'];queue={r['id']:r for r in operating['operating_queue']}
 pin=storage.get('latest_current_owned_CPU_and_production')
 if storage.get('active_sequence') and pin:
  record=read_pin(pin);launch=read_pin(queue['teacher1337_remaining17_local_lossless_storage_after0055']['launch'])
  assert launch['sequence']==storage['active_sequence'] and launch['PID']==record['supervisor_PID']
  if 'last_actual_callback' in record:
   phase=record['last_actual_callback'];progress=phase['stage']+' '+str(phase['rows'])+('/'+str(phase['total']) if 'total' in phase else '')
  else:
   assert record['stage_completion_callback_not_yet_present'] is True
   progress=record['current_phase']+'（尚无阶段完成回调，不推算完成计数）'
  if 'current_CPU_sample' in record:
   sample=record['current_CPU_sample'];assert sample['PID']==record['supervisor_PID'] and sample['CPU_cumulative_seconds']>=0
   cpu_text=sample['process_role']+'PID'+str(sample['PID'])+' CPU累计'+str(sample['CPU_cumulative_seconds'])+'秒（'+sample['observed_at']+'）'
  elif 'current_child_CPU' in record:
   child=record['current_child_CPU'];assert child['PID']>0 and child['CPU_cumulative_seconds']>=0
   cpu_text=child['stage']+'子进程PID'+str(child['PID'])+' CPU累计'+str(child['CPU_cumulative_seconds'])+'秒（采样'+child['observed_at']+'，不同阶段进程不合并累计）'
  else:
   cpu_text='整理子进程CPU累计'+str(record['compactor_CPU_cumulative_seconds'])+'秒'
  out['teacher1337_remaining17_local_lossless_storage_after0055']=(storage['active_sequence']+'原尝试最新实际阶段 '+progress+'，日志mtime='+record['production_log_mtime']+'，观察='+record['observed_at']+'；当时墙钟'+str(round(record['actual_wall_seconds'],3))+'秒、'+cpu_text+'。原17项存储合格'+str(storage['count_without_baseline0055'])+'/17，不是数值资格；必须原终态、全部见证/typed-table/schema和压缩解压SHA收集通过后才可接续下一项。旧失败库/journal保留。')
 monitor=read_pin(u['current_progress_evidence'])
 preserved=u['registered_partial_target_reports_preserved'];source=read_pin(preserved['original30source_checks'])
 ids=preserved['sequences'];assert len(ids)==len(set(ids))
 latest=u['latest_verified_progress'];assert latest['at']==monitor['at'] and latest['task_id']==monitor['task_id']
 active=latest['active_sequence_ids']
 counts=[]
 for sid in active:
  coverage=monitor['sequences'][sid].get('phase_label_coverage',{})
  for phase in ('numeric','trajectory'):
   value=coverage.get(phase,{})
   if value.get('completed',0)>0 and value.get('completed')!=value.get('expected'):
    counts.append(sid+' '+phase+' '+str(value['completed'])+'/'+str(value['expected']))
 registered=('/'.join(ids)+'共'+str(len(ids))+'份目标/轨迹/原因子报告已完整SHA读回并按原每报告来源条件核对。')
 text=registered+'原任务'+str(len(active))+'路运行，最新观察'+monitor['at']+'；实际阶段计数：'+'；'.join(counts)+'。阶段计数不是完整序列资格。继续原完整45份终态收集，再与0087及46份五项报告同库同源汇合，当前不放行训练。'
 for ident in ('teacher3407_optimized_replacement','keep_teacher3407'):out[ident]=text
 out['teacher3407_complete_six_scope_join']=('原五项'+str(u['five_scope_sequences'])+'/46来源汇总通过；目标/轨迹/原因子已有'+str(len(ids))+'份注册子集通过原每报告条件，仍须原任务全部45份终态收集，随后复用0087执行完整46序列同库同源六项汇合；当前完整六项'+str(u['complete_six_scope_sequences'])+'/46，子集不能放行训练。')
 release=read_pin(operating['evidence_refs']['mainforest2027_current_physical_release_audit'])
 assert release['grant_is_still_unused'] and not release['new_attempt_started']
 out['mainforest2027']=(release['at']+'原来源/未使用一次授权核对通过；物理空闲准入='+str(release['physical_idle_admitted'])+'；原因='+str(release['physical_rejection'])+'。不抢占、不提前入队；必须原实际UUID交集、CPU/RAM/分盘及环境/输入全部准入后才可执行。')
 completed=completed_followups(operating)
 out.update(completed['details'])
 return out

def completed_followups(operating):
 """Keep completed scope and its separate unapproved follow-up distinct."""
 q={x['id']:x for x in operating['operating_queue']};out={};bindings={};states={}
 generated_pin=operating['evidence_refs'].get('F0080_full7_generated_search_control_complete')
 if generated_pin:
  generated=read_pin(generated_pin)
  assert generated['actual_exit_code']==0 and generated['complete66_generated_baseline_raw_SHA_parity']
  assert generated['control_full7_shared_budget_and_independent_trace_verified']
  assert not generated['real_GT_or9D_or_model_evaluation_executed']
  for key in ('F0080_complete66_independent_baseline_once','F_0080_extra_source_representation_check'):
   out[key]='原来源链、完整66步独立基线和已单独授权的全7组件搜索激活控制均已完成并完整SHA读回；不重复计算或重新申请这三项授权。尚缺另项选中9D输出控制的具体授权、实际执行及独立收集，GT/完整在线/隔离同资源证据仍未通过；完整F/H/I/K保持未完成。'
   bindings[key]={'completed_followup_control_evidence':generated_pin}
 selected_pin=operating['evidence_refs'].get('F0080_selected9D_pair_complete_readback')
 if selected_pin:
  selected=read_pin(selected_pin)
  assert selected['baseline_original_all7_outputs_within1e8'] and selected['staged_original_cell_database_and_oracle_current_SHA']
  assert len(selected['all6_output_files_full_SHA'])==6
  for pin in selected['all6_output_files_full_SHA'].values():read_bytes_pin=ref(pin['path']);assert read_bytes_pin==pin
  assert not selected['full_F_H_I_K_A_K_accepted'] and not selected['new_model_GT_or_search']
  count=len(selected['comparison']['changed_common_above_original_tolerance'])
  for key in ('F0080_complete66_independent_baseline_once','F_0080_extra_source_representation_check'):
   out[key]='原来源链、66步基线、全7组件搜索激活控制及另项获批选中9D输出对照均已完成并完整SHA读回，不重复执行。原输出全部通过1e-8复现，控制对照有'+str(count)+'个共同track至少一项状态输出超出原容差（本次为均值；协方差和分数仍在容差内）；此项只证明局部当前输出影响，GT质量、完整在线干预和正式同资源证据仍缺，完整F/H/I/K未通过。'
   bindings.setdefault(key,{})['completed_selected9D_followup']=selected_pin
  key='F0080_selected9D_pair_once'
  bindings[key]={'category':'completed','numeric_execution':True,'first_execution_authority_received':True,'authority_consumed_once':True,'authorization':selected['authorization'],'complete_readback':selected_pin,'authority':'Specific direct human selected9D pair and complete readback approved once; consumed and original baseline parity plus6-file fullSHA collection passed; no retry.'}
  states[key]='authorized_selected9D_pair_and6output_SHA_complete_original_baseline_passed_local_effect_only'
  out[key]='已按选中9D专项一次批准完成，原7组件输出1e-8复现通过，全部6产物完整SHA读回；对照有'+str(count)+'个共同track的状态输出超出原容差。无GT/模型/搜索/完整序列执行，不重复计算；后续仍缺GT质量、完整在线因果和隔离同资源证据。'
 index_pin=operating['evidence_refs']['teacher1337_current_qualified_source_model_index'];index=read_pin(index_pin)
 accepted={r['sequence']:r for r in index['rows'] if r['scoped_target_report_joined'] and r['factor_parity_accepted']}
 if '0055' in accepted:
  assert accepted['0055']['events']==199 and accepted['0055']['original_final_model_forward_rows']==3123
  key='teacher1337_0055_local_lossless_storage_only'
  read_pin(q[key]['completed_evidence'])
  out[key]='本项原无损存储已完整通过；后续0055首次六项/3123原因子/来源与模型同源汇合也已通过，见当前合格索引。存储资格与数值资格分别保留，不重复准备入口或重新运行0055。'
  states[key]='complete_lossless_storage_separate_followup0055_full_numeric_already_qualified'
  bindings[key]={'separate_completed_numeric_index':index_pin}
 if '0057' in accepted:
  key='teacher1337_first0057_complete_once';row=q[key]
  assert row['category']=='completed' and row['actual_attempt']['complete_six_oracle_or_factor_acceptance']
  grant=read_pin(row['actual_authorization']);assert grant['approved'] and grant['direct_human_reply_received']
  assert accepted['0057']['events']==183 and accepted['0057']['original_final_model_forward_rows']==5525
  bindings[key]={'authority':'Direct human0057 first complete attempt and series alias share one slot; consumed once, original complete collection and same-source join passed; not unused.',
   'authority_historical_initial_text':row.get('authority_historical_initial_text',row['authority']),
   'authority_consumed_once':True,'current_authority_source':row['actual_authorization'],'completed_same_source_index':index_pin}
 # These are already requested gates, not newly inferred restrictions. A later
 # explicit grant changes the row and disables this pending-only derivation.
 key='V2V_unit6_held_complete_preparation';row=q[key]
 if row.get('specific_authority_requested') and row.get('specific_authority_received') is False:
  prep=read_pin(row['execution_evidence'])
  assert not any(prep[x] for x in ('authority_received','Task_created','published','model_or_replay_or_numeric_started'))
  bindings[key]={'category':'needs_authorization','pending_authorization_source':row['execution_evidence']}
 key='V2V_pose';row=q[key]
 if row.get('fixture_control_authorization')=='specific once control requested; no answer received':
  prep=read_pin(row['fixture_candidate_preparation'])
  assert not prep['new_numeric_run_started'] and not prep['new_numeric_acceptance']
  assert any('Awaiting specific human control grant' in str(prep.get(k,'')) for k in ('reason',))
  bindings[key]={'category':'needs_authorization','pending_authorization_source':row['fixture_candidate_preparation']}
 return {'details':out,'bindings':bindings,'states':states}

def states(operating):
 t=operating['current_snapshot']['teacher1337'];out={};active=t.get('current_active_sequence_attempt',{})
 if active.get('status')=='running_first_authorized_full_attempt':
  sid=active['sequence'];out['teacher1337_remaining36']=(str(t['full_sequences'])+'_of46_complete_'+str(t['remaining'])+'_remaining_'+sid+'_first_full_attempt_running')
  if sid=='0048':out['teacher1337_first0048_and0016_complete_once']='0048_stage19_SHA_and_frozen_preflight_passed_first_numeric_running_0016_held'
  if sid=='0016':out['teacher1337_first0048_and0016_complete_once']='0048_full_qualified_0016_stage19_SHA_and_frozen_preflight_passed_first_numeric_running'
 storage=t['local_storage_series_current']
 if storage.get('active_sequence'):
  active_sid=storage['active_sequence'];out['teacher1337_remaining17_local_lossless_storage_after0055']=(str(storage['count_without_baseline0055'])+'of17_storage_qualified_'+active_sid+('_specific_authorized_retry_new_directory_running' if storage.get('active_retry_authorization') else '_first_storage_attempt_running'))
 out.update(completed_followups(operating)['states'])
 return out

def current_bindings(operating):
 t=operating['current_snapshot']['teacher1337'];out={};active=t.get('current_active_sequence_attempt',{})
 if active.get('sequence') in ('0048','0016'):
  read_pin(active['phase_evidence'])
  out['teacher1337_remaining36']={'current_active_sequence_attempt':active}
  out['teacher1337_first0048_and0016_complete_once']={'current_attempt':active,'numeric_execution':active['status']=='running_first_authorized_full_attempt'}
 storage=t['local_storage_series_current'];pin=storage.get('latest_current_owned_CPU_and_production')
 if storage.get('active_sequence') and pin:
  record=read_pin(pin);queue={r['id']:r for r in operating['operating_queue']};row=queue['teacher1337_remaining17_local_lossless_storage_after0055'];launch=read_pin(row['launch'])
  assert launch['sequence']==storage['active_sequence'] and launch['PID']==record['supervisor_PID']
  out['teacher1337_remaining17_local_lossless_storage_after0055']={'current_exit_wait_session':storage['exit_wait_session'],'exit_wait_session':storage['exit_wait_session'],'terminal_collector':ref(row['collector']),'current_progress_evidence':pin,'current_live_storage_observation':pin,'current_actual_stage':pin,'latest_actual_proof':pin}
 out.update(completed_followups(operating)['bindings'])
 return out

def main():
 f=P/'operating-plan-current.json';raw=f.read_bytes();o=json.loads(raw);derived=details(o);derived_states=states(o);bindings=current_bindings(o)
 at=datetime.datetime.now().astimezone();d=P/('current-queue-source-reconciliation-'+at.strftime('%Y%m%dT%H%M%S'));d.mkdir()
 (d/'operating-plan.before.json').write_bytes(raw);changes=[]
 for row in o['operating_queue']:
  if row['id'] in derived:
   new=derived[row['id']]
   if row['next']!=new:changes.append(dict(id=row['id'],old=row['next'],new=new));row['next']=new
  if row['id'] in derived_states:
   value=derived_states[row['id']]
   if row['state']!=value:changes.append(dict(id=row['id'],field='state',old=row['state'],new=value));row['state']=value
  for key,value in bindings.get(row['id'],{}).items():
   if row.get(key)!=value:changes.append(dict(id=row['id'],field=key,old=row.get(key),new=value));row[key]=copy.deepcopy(value)
 o['at']=at.isoformat();f.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n')
 proof=dict(at=at.isoformat(),kind='current_queue_source_derived_prose_reconciliation_v1',changes=changes,source_observations_not_refreshed_or_retimed=True,teacher_numeric_qualified_counts_unchanged=True,scope_packages=list('ABCDEFGHIJK'),goal_complete=False,experiment_or_network_or_task_calls=0)
 (d/'source-derived-current-prose.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(record=str(d/'source-derived-current-prose.json'),changed_current_entries=len(changes))))
if __name__=='__main__':main()
