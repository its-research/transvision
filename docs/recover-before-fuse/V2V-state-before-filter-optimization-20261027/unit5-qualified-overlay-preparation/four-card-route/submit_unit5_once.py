from pathlib import Path
import json,hashlib,datetime,contextlib,io
P=Path(__file__).resolve().parent
SUPPORT=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026')
QUEUE='fba9d89ec29e485a9f35df12dd7639ad';WORKER='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
def main():
 from clearml import Task
 from clearml.backend_api.session import Session
 def api(s,a,p):
  r=Session().send_request(s,a,json=p);r.raise_for_status();return r.json()['data']
 def resources():
  ws=api('workers','get_all',{})['workers'];now=datetime.datetime.now(datetime.timezone.utc);selected=[w for w in ws if w['id'].startswith('ubuntu26-2:gpu')]
  assert {w['id'] for w in selected}=={WORKER,'ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
  assert all(0<=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<90 for w in selected)
  four={'ubuntu26-2:gpu0,1,2,3':set(range(4)),'ubuntu26-2:gpu4,5,6,7':set(range(4,8)),WORKER:set(range(8))}
  eligible=[w['id'] for w in selected if w['id']!=WORKER and not w.get('task') and not any(other.get('task') and four[w['id']]&four[other['id']] for other in selected)]
  assert eligible, 'no physically disjoint idle four-card worker'
  serving={w['id'] for w in ws if any(q['id']==QUEUE for q in w.get('queues',[]))}
  assert serving==set(four)-{WORKER}, 'queue is not limited to the two known four-card workers'
  qs=api('queues','get_all',{'id':[QUEUE,'9f096a047a6c426fae3650186aebd8ff']})['queues'];assert len(qs)==2 and all(not q.get('entries') for q in qs)
  return {'at':now.isoformat(),'eligible_workers':eligible,'physical_intersection_verified':True,'workers':[{'id':w['id'],'task':w.get('task')} for w in selected],'both_queues_empty':True}
 f=P/'unit5-submission.json';assert not f.exists()
 admission=json.loads((P/'readonly-four-card-resource-collection-observed.json').read_text());assert admission['status']=='completed' and admission['full_SHA_readback_verified'] and admission['physical_GPU_set_verified'] and admission['all_resource_floors_passed']
 assert (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(admission['resources']['at'])).total_seconds()<900
 assert json.loads((SUPPORT.parent/'unit0-six-checks-terminal-readback-20261026.json').read_text())['six_declared_checks_completed']
 assert json.loads((SUPPORT/'unit1-six-checks-terminal-readback-20261026.json').read_text())['six_checks_accepted_scoped_unit']
 assert json.loads((SUPPORT/'unit2-six-checks-terminal-readback-20261026.json').read_text())['six_checks_accepted_scoped_unit']
 row=json.loads((P/'four-card-wrapper-source-parity.json').read_text());assert row['unit_index']==5 and row['PLAN_AST_identical'] and row['four_CUDA_numerical_gates_AST_identical']
 row=dict(row,source=str(P/'unit5-qualified-output-prefilter-bootstrap.py'),sha256=row['four_card_bootstrap_sha256'])
 src=Path(row['source']).read_text();assert hashlib.sha256(src.encode()).hexdigest()==row['sha256'];compile(src,'complete_original_unit5.py','exec')
 prior=Task.get_task(task_id='54b3b6d665554376acc7bfeee2b72f26');assert str(prior.status)=='completed'
 previous=Task.get_task(task_id='b71c2e8c7e6b49019936768ac07d452d');previous.reload();assert str(previous.status)=='completed'
 predecessor=Path('/Volumes/Data/test/recover-before-fuse/V2V-first-five-complete-case-readback-20261027T2158/five-complete-cases-terminal-readback.json')
 assert hashlib.sha256(predecessor.read_bytes()).hexdigest()=='51e7e94db7b6d21af0503706d8213472efb4940e3f04c8969d0b5407a3c4d097'
 receipt=json.loads(predecessor.read_bytes());assert receipt['observed_pipeline_exit_code']==0 and receipt['counts']['cases']==5
 assert not receipt['full81_accepted']
 name='V2V complete qualified-output-prefilter unit5 four-card ubuntu26-2 20261028';assert not Task.get_tasks(project_name=prior.get_project_name(),task_name='^'+name+'$')
 assert not Task.get_tasks(project_name=prior.get_project_name(),task_name='^V2V complete qualified-output-prefilter unit5 ubuntu26-2 20261027$')
 container=prior.data.to_dict()['container'];args=container.get('arguments','');assert '--gpus' not in args and '--cpus' not in args and '--memory' not in args
 state={'status':'create_requested','resources':resources(),'unit_index':5,'source_sha256':row['sha256'],'teacher_modified':False,'automatic_retry':False,'remaining80_scope_unchanged':True}
 with f.open('x') as out:json.dump(state,out,indent=2)
 def save():f.write_text(json.dumps(state,indent=2))
 t=Task.clone(source_task=prior,name=name);state.update(task_id=t.id,status='created');save();script=prior.data.script.to_dict();script.update(repository='',entry_point='complete_original_unit5.py',working_dir='.',diff=src);api('tasks','edit',{'task':t.id,'script':script});t.set_parameters({});t.set_tags(['V2V','ubuntu26-2','complete-original-sequence','unit5','original-budget']);t.reload();assert t.data.script.diff==src;assert t.data.to_dict()['container']==prior.data.to_dict()['container'];state['resources']=resources();state['status']='enqueue_requested';save();Task.enqueue(t,queue_id=QUEUE);t.reload();state['status']=str(t.status);save();return state
if __name__=='__main__':
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):r=main()
 print(json.dumps(r))
