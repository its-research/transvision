"""One target's shared-cache progress only; no PID, DB, model or GPU access."""
from pathlib import Path
import datetime,hashlib,json,time
TARGET='abaf7070a8ac4a5597dfedf88f7c8806'
SOURCE='545dcf3b1c785f3dd41d8499a20e31e1b816a827e3b0032d4df33fe3dca5f768'
ROOT=Path('/clearml_agent_cache')/('rbf-full46-'+TARGET)
HOST='http://10.100.34.118:8081'
FIELDS={'stage','phase','status','rank','device','sequence','sequence_id','event','event_index','events','completed','total','wall_seconds','CPU_seconds','current_phase','label_counts','tree_verifications_started','tree_verifications_completed','prefix_rows','exit_code','error','complete','automatic_retry','observed_epoch','at','kind','attempt_id'}
FIELDS.update({'record','observed_at','unit','elapsed_seconds','seconds_since_actual_progress','recent_rate_per_second','rate_window_seconds','eta_seconds','eta_unknown_reason','eta_scope','eta_method','outcome','scientific_acceptance'})
def strict(raw):
 def pairs(items):
  out={}
  for k,v in items:
   if k in out:raise ValueError('duplicate field')
   out[k]=v
  return out
 return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite')))
def ordinary(p):
 if any(q.is_symlink() for q in (p,*p.parents)):raise ValueError('symlink path')
 if not p.is_file():raise ValueError('regular file required')
 return p
def small_json(p):
 p=ordinary(p)
 if p.stat().st_size>2*1024**2:raise ValueError('metadata too large')
 return strict(p.read_bytes())
def selected(value):
 if isinstance(value,dict):return {k:selected(v) for k,v in value.items() if k in FIELDS or k in {'progress','child_record','numeric','trajectory','started'}}
 if isinstance(value,list):return [selected(v) for v in value[:8]]
 if isinstance(value,str):return value[:500]
 return value

def snapshot(root):
 root=Path(root)
 if not root.is_dir():return {'stage':'workspace_not_visible','files':[]}
 if any(q.is_symlink() for q in (root,*root.parents)):raise ValueError('symlink workspace')
 request=root/'request.json'
 if not request.exists():return {'stage':'request_not_visible','files':[]}
 if small_json(request).get('attempt_id')!=TARGET:raise ValueError('target identity differs')
 names=['bootstrap-result.json','attempt/complete-input-readback.json','attempt/resource-observation.json','attempt/pipeline-terminal.json']
 for rank in range(1,8):
  names += [f'attempt/ranks/rank{rank}/'+n for n in ('launch.json','terminal.json','eta.jsonl','stdout.log','stderr.log')]
 rows=[]
 for n in names:
  p=root/n
  if not p.exists():continue
  p=ordinary(p);stat=p.stat();r={'name':n,'bytes':stat.st_size,'mtime_ns':stat.st_mtime_ns}
  if n.endswith('.json'):
   r['record']=selected(small_json(p))
  else:
   with p.open('rb') as f:
    start=max(0,stat.st_size-65536);f.seek(start);data=f.read(65536)
   lines=data.splitlines();lines=lines[1:] if start else lines
   records=[];errors=[]
   for line in lines[-32:]:
    try:value=strict(line)
    except (ValueError,UnicodeDecodeError):
     text=line.decode('utf-8','replace')
     if any(x in text for x in ('Traceback','AssertionError','ModuleNotFoundError','RuntimeError','ImportError')):errors.append(text[:500])
     continue
    if isinstance(value,dict):records.append(selected(value))
   r['tail_records']=records[-4:];r['error_lines']=errors[-4:]
   r['diagnostic_tail_only']=True
   r['full_ETA_hash_chain_verified']=False
  rows.append(r)
 return {'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'target_shared_cache_metadata','files':rows}

def main():
 from clearml import Task
 target=Task.get_task(task_id=TARGET);target.reload()
 assert hashlib.sha256(target.data.script.diff.encode()).hexdigest()==SOURCE
 assert target.data.last_worker in {'10.100.34.18-A100:gpu0,1,2,3','10.100.34.18-A100:gpu4,5,6,7'}
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='single target shared-cache readonly progress',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=HOST)
 report={'target':TARGET,'target_source_SHA256':SOURCE,'target_status_before':str(target.status),'observations':[],'GPU_or_PID_or_memory_or_environment_or_database_or_model_access':False,'signals_or_task_mutation':False,'automatic_retry':False,'scientific_acceptance':False}
 try:
  report['observations'].append(snapshot(ROOT));time.sleep(5);report['observations'].append(snapshot(ROOT))
  target.reload();assert hashlib.sha256(target.data.script.diff.encode()).hexdigest()==SOURCE
  report['target_status_after']=str(target.status)
 except BaseException as exc:
  report['failure']=repr(exc);raise
 finally:
  p=Path('/tmp')/('target-progress-'+task.id+'.json');p.write_text(json.dumps(report,indent=2,allow_nan=False));task.upload_artifact('readonly-target-progress',artifact_object=str(p),wait_on_upload=True)
if __name__=='__main__':main()
