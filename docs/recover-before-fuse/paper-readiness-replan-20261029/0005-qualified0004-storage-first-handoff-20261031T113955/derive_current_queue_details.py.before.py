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
 storage=t['local_storage_series_current'];queue={r['id']:r for r in operating['operating_queue']}
 pin=storage.get('latest_current_owned_CPU_and_production')
 if storage.get('active_sequence') and pin:
  record=read_pin(pin);launch=read_pin(queue['teacher1337_remaining17_local_lossless_storage_after0055']['launch'])
  assert launch['sequence']==storage['active_sequence'] and launch['PID']==record['supervisor_PID']
  phase=record['last_actual_callback'];progress=phase['stage']+' '+str(phase['rows'])+('/'+str(phase['total']) if 'total' in phase else '')
  if 'current_child_CPU' in record:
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
 return out

def states(operating):
 t=operating['current_snapshot']['teacher1337'];out={};active=t.get('current_active_sequence_attempt',{})
 if active.get('status')=='running_first_authorized_full_attempt':
  sid=active['sequence'];out['teacher1337_remaining36']=(str(t['full_sequences'])+'_of46_complete_'+str(t['remaining'])+'_remaining_'+sid+'_first_full_attempt_running')
  if sid=='0048':out['teacher1337_first0048_and0016_complete_once']='0048_stage19_SHA_and_frozen_preflight_passed_first_numeric_running_0016_held'
 storage=t['local_storage_series_current']
 if storage.get('active_sequence'):
  active_sid=storage['active_sequence'];out['teacher1337_remaining17_local_lossless_storage_after0055']=(str(storage['count_without_baseline0055'])+'of17_storage_qualified_'+active_sid+('_specific_authorized_retry_new_directory_running' if storage.get('active_retry_authorization') else '_first_storage_attempt_running'))
 return out

def current_bindings(operating):
 t=operating['current_snapshot']['teacher1337'];out={};active=t.get('current_active_sequence_attempt',{})
 if active.get('sequence')=='0048':
  read_pin(active['phase_evidence'])
  out['teacher1337_remaining36']={'current_active_sequence_attempt':active}
  out['teacher1337_first0048_and0016_complete_once']={'current_attempt':active,'numeric_execution':active['status']=='running_first_authorized_full_attempt'}
 storage=t['local_storage_series_current'];pin=storage.get('latest_current_owned_CPU_and_production')
 if storage.get('active_sequence') and pin:
  record=read_pin(pin);queue={r['id']:r for r in operating['operating_queue']};row=queue['teacher1337_remaining17_local_lossless_storage_after0055'];launch=read_pin(row['launch'])
  assert launch['sequence']==storage['active_sequence'] and launch['PID']==record['supervisor_PID']
  out['teacher1337_remaining17_local_lossless_storage_after0055']={'current_exit_wait_session':storage['exit_wait_session'],'exit_wait_session':storage['exit_wait_session'],'terminal_collector':ref(row['collector']),'current_progress_evidence':pin,'current_live_storage_observation':pin,'current_actual_stage':pin,'latest_actual_proof':pin}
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
