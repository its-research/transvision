"""Read-only inspection of the one explicitly authorized attempt. No dispatch or retry."""
from pathlib import Path
import datetime,hashlib,json,sys
P=Path(__file__).resolve().parent
BOOTSTRAP_SHA='5811a1d506b11beefbaecca7a6227a59f2a83fe1febae9999a8a5ab06dbc31d6'
TASK_ID='b71c2e8c7e6b49019936768ac07d452d'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 assert not sys.flags.optimize
 sub=json.loads((P/'full-unit4-retry-submission.json').read_bytes())
 auth=P/'direct-human-full-unit4-once-authorization.json'
 assert sub['task_id']==TASK_ID and sub['source_sha256']==BOOTSTRAP_SHA
 assert sha(auth)==sub['authorization_sha256']
 a=json.loads(auth.read_bytes())
 assert a['approved'] is True and type(a['execution_count']) is int and a['execution_count']==1
 assert a['scope']=='V2V_unit4_complete180_output_prefilter_retry_once'
 assert sha(P/'complete-unit4-output-prefilter-bootstrap.py')==BOOTSTRAP_SHA
 from clearml import Task
 task=Task.get_task(task_id=TASK_ID);task.reload()
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==BOOTSTRAP_SHA
 samples=[];errors=[]
 for block in task.get_reported_console_output(number_of_reports=10):
  for line in block.splitlines():
   try:item=json.loads(line)
   except ValueError:
    if len(line)<300 and any(w in line for w in ('Traceback','AssertionError','RuntimeError','work cap exceeded','Killed')):errors.append(line)
    continue
   if isinstance(item,dict) and isinstance(item.get('phase'),str):
    samples.append({k:item[k] for k in ('phase','unit_index','sequence','wall_seconds','process_CPU_seconds','output_bytes') if k in item})
 now=datetime.datetime.now().astimezone();status=str(task.status)
 terminal=status in ('completed','failed','stopped')
 result={'at':now.isoformat(),'task_id':TASK_ID,'status':status,'worker':task.data.to_dict().get('last_worker'),'artifacts':sorted(task.artifacts),'production_samples':samples[-5:],'error_summary':errors[-5:],'source_and_once_authority_binding_passed':True,'terminal':terminal,'terminal_collection_required_if_not_already_started':terminal,'collector_not_run_by_this_observer':True,'task_modified':False,'automatic_retry':False,'numeric_accepted':False}
 out=P/('observed-current-attempt-'+now.strftime('%Y%m%dT%H%M%S%f')+'.json')
 with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(dict(result,record=str(out))))
if __name__=='__main__':main()
