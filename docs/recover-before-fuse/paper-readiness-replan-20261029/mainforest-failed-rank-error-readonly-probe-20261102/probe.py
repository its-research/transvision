"""Exact failed-rank stderr only in addition to exact-task progress; no model, database, GPU, proc or environment reads."""
from pathlib import Path
import datetime,hashlib,json,os,stat,time
TARGET='6291e52825e245a08c9a113fd80d1707'
BOOTSTRAP='95a7179a55056cf61510e8a0ccf60ef6d96b39575d3c4b9e62752a0f9d3fa210'
WORKER='10.100.34.18-A100:gpu0,1,2,3,4,5,6,7'
ROOT=Path('/clearml_agent_cache')/('rbf-full46-'+TARGET)
FIELDS={'stage','observed_at','completed','total','unit','elapsed_seconds','seconds_since_actual_progress','recent_rate_per_second','rate_window_seconds','eta_seconds','eta_unknown_reason','eta_scope','outcome','scientific_acceptance'}

def strict(raw):
 def pairs(rows):
  out={}
  for k,v in rows:
   if k in out:raise ValueError('duplicate JSON key')
   out[k]=v
  return out
 return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))

def safe(root,relative):
 assert root.name=='rbf-full46-'+TARGET and not root.is_symlink()
 rel=Path(relative);assert not rel.is_absolute() and '..' not in rel.parts
 path=root/rel
 for q in [path,*path.parents]:
  if q.is_symlink():raise ValueError('symlink evidence refused')
 return path

def bounded(root,relative,limit):
 path=safe(root,relative)
 if not path.exists():return None
 flags=os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0)
 fd=os.open(path,flags)
 try:
  info=os.fstat(fd);assert stat.S_ISREG(info.st_mode),'ordinary evidence file required'
  assert info.st_size<=limit,'diagnostic read bound; not an experiment cap'
  with os.fdopen(fd,'rb',closefd=False) as f:raw=f.read(limit+1)
  assert len(raw)<=limit
  return raw
 finally:os.close(fd)

def eta(root,rank):
 rel=f'attempt/ranks/rank{rank}/eta.jsonl';raw=bounded(root,rel,2*1024**2)
 if raw is None:return dict(present=False)
 complete=raw.rsplit(b'\n',1)[0]+b'\n' if b'\n' in raw else b''
 head='0'*64;sequence=0;last=None
 for line in complete.splitlines():
  row=strict(line);assert set(row)=={'attempt_id','sequence','previous_sha256','record','sha256'}
  assert row['attempt_id']==TARGET+'-rank'+str(rank) and type(row['sequence']) is int and row['sequence']==sequence+1 and row['previous_sha256']==head
  claimed=row.pop('sha256');body=json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode();assert hashlib.sha256(body).hexdigest()==claimed
  assert isinstance(row['record'],dict);last={k:v for k,v in row['record'].items() if k in FIELDS};head=claimed;sequence+=1
 return dict(present=True,observed_file_bytes=len(raw),complete_records_verified=sequence,head=head,last=last,partial_trailing_line=(len(complete)!=len(raw)),first_observation_cannot_prove_absence_of_valid_prefix_rollback=True)

def snapshot(root):
 assert root.name=='rbf-full46-'+TARGET
 if not root.exists():return dict(workspace_present=False,actual_progress_unknown=True)
 request=bounded(root,'request.json',512*1024)
 if request is None:return dict(workspace_present=True,request_not_yet_present=True,actual_progress_unknown=True)
 request=strict(request);assert request['attempt_id']==TARGET
 ranks=[]
 for rank in range(1,8):
  row=dict(rank=rank)
  try:row['eta']=eta(root,rank)
  except (AssertionError,ValueError,OSError) as exc:row['eta_read_diagnostic']=type(exc).__name__+':'+str(exc)
  for name in ['stdout.log','stderr.log']:
   path=safe(root,f'attempt/ranks/rank{rank}/{name}')
   if path.exists():
    s=path.lstat();assert stat.S_ISREG(s.st_mode);row[name]=dict(bytes=s.st_size,mtime_ns=s.st_mtime_ns,contents_not_read=True)
  raw=bounded(root,f'attempt/ranks/rank{rank}/terminal.json',64*1024)
  if raw is not None:
   terminal=strict(raw);row['terminal']={k:terminal[k] for k in ['rank','exit_code','wall_seconds','retried','complete'] if k in terminal}
  if rank in (1,3,4) and row.get('terminal',{}).get('exit_code')==1:
   raw_error=bounded(root,f'attempt/ranks/rank{rank}/stderr.log',16*1024)
   if raw_error is not None:row['failed_rank_stderr_text']=raw_error.decode('utf-8',errors='strict')
  ranks.append(row)
 return dict(workspace_present=True,request_attempt_id_matched=True,ranks=ranks,scientific_acceptance=False)

def main():
 from clearml import Task
 task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',task_name='Exact mainforest failed ranks stderr read-only once',reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri='http://10.100.34.118:8081')
 task.reload();assert task.data.last_worker==WORKER
 parent=Task.get_task(task_id=TARGET);parent.reload();assert hashlib.sha256(parent.data.script.diff.encode()).hexdigest()==BOOTSTRAP
 assert parent.data.last_worker=='10.100.34.18-A100:gpu0,1,2,3'
 before=snapshot(ROOT);start=time.monotonic();time.sleep(5);after=snapshot(ROOT);wall=time.monotonic()-start
 parent.reload()
 result=dict(at=datetime.datetime.now().astimezone().isoformat(),target=TARGET,target_status=str(parent.status),diagnostic_task=task.id,worker=task.data.last_worker,sample_wall_seconds=wall,before=before,after=after,task_specific_CPU_not_read=True,call_stack_not_read=True,CPU_activity_not_proof_of_work=True,live_task_modified=False,signals_sent=False,GPU_calls=False,database_or_model_payloads_read=False,full_scientific_acceptance=False)
 path=Path('/tmp')/('rbf-mainforest-readonly-'+task.id+'.json')
 with path.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
 assert task.upload_artifact('readonly-progress',artifact_object=str(path),wait_on_upload=True,retries=0)
 print(json.dumps(dict(diagnostic_task=task.id,target=TARGET,target_status=str(parent.status),read_only=True,scientific_acceptance=False)))
 task.close()
if __name__=='__main__':main()
