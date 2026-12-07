"""Derive current queue prose from SHA-bound observations; no experiment calls."""
from pathlib import Path
import datetime,hashlib,json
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

def main():
 f=P/'operating-plan-current.json';raw=f.read_bytes();o=json.loads(raw);derived=details(o)
 at=datetime.datetime.now().astimezone();d=P/('current-queue-source-reconciliation-'+at.strftime('%Y%m%dT%H%M%S'));d.mkdir()
 (d/'operating-plan.before.json').write_bytes(raw);changes=[]
 for row in o['operating_queue']:
  if row['id'] in derived:
   new=derived[row['id']]
   if row['next']!=new:changes.append(dict(id=row['id'],old=row['next'],new=new));row['next']=new
 o['at']=at.isoformat();f.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n')
 proof=dict(at=at.isoformat(),kind='current_queue_source_derived_prose_reconciliation_v1',changes=changes,source_observations_not_refreshed_or_retimed=True,teacher_numeric_qualified_counts_unchanged=True,scope_packages=list('ABCDEFGHIJK'),goal_complete=False,experiment_or_network_or_task_calls=0)
 (d/'source-derived-current-prose.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(dict(record=str(d/'source-derived-current-prose.json'),changed_current_entries=len(changes))))
if __name__=='__main__':main()
