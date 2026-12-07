"""Once-only fullunit4 corrected production dispatch; fresh direct authority required."""
from pathlib import Path
import argparse,datetime,hashlib,json
P=Path(__file__).resolve().parent
QUEUE='9f096a047a6c426fae3650186aebd8ff'
WORKER='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
SCOPE='V2V_unit4_complete180_output_prefilter_retry_once'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def validate_candidate_and_authority(auth,prep,source):
 assert auth['approved'] is True and auth['scope']==SCOPE and auth['execution_count']==1 and auth['direct_human_reply']
 assert auth['bootstrap_sha256']==sha(source)==prep['candidate_bootstrap_sha256']
 assert auth['candidate_source_sha256']=='37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe'
 assert auth['original_failed_task']=='8e05134bd9fa4b3a88b6e0217b803be2' and auth['original_units_sha256']=='028f962f47ae98b02a432ddf76e8a3303d7ff53ef3823d03354e36b5301be87d'
 assert type(auth['execution_count']) is int and isinstance(auth['direct_human_reply'],str) and bool(auth['direct_human_reply'].strip())
 assert auth['independent_pipeline_sha256']==sha(P/'run_complete_unit4_six_checks.py')=='bf8e37c946f636b4d4cfa7903f340c0ef1338a9ea0ccbb0745ff099314010783'
 return True

def main():
 from clearml import Task
 from clearml.backend_api.session import Session
 ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True);a=ap.parse_args();assert not __import__('sys').flags.optimize
 auth=json.loads(a.authorization.read_bytes());prep=json.loads((P/'complete-unit4-candidate-preparation.json').read_bytes());source=P/'complete-unit4-output-prefilter-bootstrap.py'
 validate_candidate_and_authority(auth,prep,source)
 def api(service,action,payload):
  r=Session().send_request(service,action,json=payload);r.raise_for_status();return r.json()['data']
 def resources():
  ws=api('workers','get_all',{})['workers'];now=datetime.datetime.now(datetime.timezone.utc);selected=[w for w in ws if w['id'].startswith('ubuntu26-2:gpu')]
  assert {w['id'] for w in selected}=={WORKER,'ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'}
  assert all(not w.get('task') and 0<=(now-datetime.datetime.fromisoformat(w['last_activity_time'])).total_seconds()<90 for w in selected)
  assert [w['id'] for w in ws if any(q['id']==QUEUE for q in w.get('queues',[]))]==[WORKER]
  qs=api('queues','get_all',{'id':[QUEUE,'fba9d89ec29e485a9f35df12dd7639ad']})['queues'];assert len(qs)==2 and all(not q.get('entries') for q in qs)
  return {'at':now.isoformat(),'overlapping_workers_all_idle':[w['id'] for w in selected],'in_container_exact_physical_UUID_and_environment_checks_still_required':True}
 statefile=P/'full-unit4-retry-submission.json';assert not statefile.exists()
 prior=Task.get_task(task_id=auth['original_failed_task']);prior.reload();assert str(prior.status)=='failed' and hashlib.sha256(prior.data.script.diff.encode()).hexdigest()=='2767f1cfe5e7e409c42cf00da6051326bb3869fc29f8ae787a9ae9e7adc407ed'
 assert 'failed-partial-unit' in prior.artifacts
 control=P.parent/'committed-event83-approved-control-full-readback.json';c=json.loads(control.read_bytes());assert c['actual_parent_exit_code']==0 and c['authorization_consumed_once_completed'] is True and c['qualified_scope']['all_controlled_outputs_byte_exact'] is True
 for name,pin in c['receipts_full_byte_readback'].items():assert sha(Path(name))==pin['sha256']
 name='V2V complete unit4 output-prefilter corrected once ubuntu26-2 20261027';assert not Task.get_tasks(project_name=prior.get_project_name(),task_name='^'+name+'$')
 state={'at':datetime.datetime.now().astimezone().isoformat(),'status':'create_requested','unit_index':4,'source_sha256':sha(source),'authorization_sha256':sha(a.authorization),'resources':resources(),'teacher_modified':False,'automatic_retry':False,'full81_accepted':False}
 save(statefile,state)
 # From here an unknown API outcome is not permission to clone/enqueue again. Inspect saved task/name.
 def update():
  tmp=statefile.with_name(statefile.name+'.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(statefile)
 task=Task.clone(source_task=prior,name=name);state.update(task_id=task.id,status='created');update()
 script=prior.data.script.to_dict();script.update(repository='',entry_point='complete_unit4_output_prefilter.py',working_dir='.',diff=source.read_text());api('tasks','edit',{'task':task.id,'script':script})
 task.set_parameters({'Execution/unit4_prefilter_retry_authorization':json.dumps(auth,sort_keys=True)});task.set_tags(['V2V','ubuntu26-2','unit4','output-prefilter','original-budget-65536','once-only-corrected-retry']);task.reload()
 assert task.data.script.diff==source.read_text() and task.data.to_dict()['container']==prior.data.to_dict()['container']
 state['resources']=resources();state['status']='enqueue_requested';update();Task.enqueue(task,queue_id=QUEUE);task.reload();state['status']=str(task.status);update();print(json.dumps({'task_id':task.id,'status':str(task.status),'numeric_accepted':False,'full81_accepted':False}))
if __name__=='__main__':main()
