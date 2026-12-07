"""Explicit numerical authorization required. Preflight never launches a container."""
from pathlib import Path
import argparse,datetime,hashlib,json,shlex,subprocess,sys,time
from collect_pilot0087 import P,REMOTE,CONTAINER,ENTRY_SHA,PLAN_SHA,sha,save,ssh,validator
TASK='cf529ba944c04448bb371e1b45a98a7c'
SCOPE='teacher3407_complete_sequence0087_independent_numeric_once'
def gate_A100(out):
 from clearml import Task
 from clearml.backend_api.services.v2_9 import events
 task=Task.get_task(task_id=TASK);task.reload();assert str(task.status)=='in_progress'
 submission=json.loads((P.parents[2]/'teacher-a100-numeric-migration-20261026/numeric-submission.json').read_bytes())
 assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==submission['source_sha256']
 assert 'independent-targets-0087' not in task.artifacts and 'execution-0087' not in task.artifacts
 cursor=None;seen=set();production=[];latest=0;pages=0
 # Full bounded log scan from earliest to latest, with overlap. No omitted-page assumption.
 for pages in range(1,101):
  request=events.GetTaskLogRequest(task=TASK,batch_size=1000,navigate_earlier=False,from_timestamp=cursor,order='asc')
  response=task.send(request).wait();assert response.ok();rows=response.response_data.get('events',[])
  fresh=[]
  for row in rows:
   key=json.dumps(row,sort_keys=True);ts=row['timestamp'];latest=max(latest,ts)
   if key in seen:continue
   seen.add(key);fresh.append(row)
   for line in row.get('msg','').splitlines():
    try:x=json.loads(line[line.index('{'):])
    except (ValueError,json.JSONDecodeError):continue
    if isinstance(x,dict) and str(x.get('phase','')).startswith('sequence_'):
     production.append({'timestamp':ts,**{k:x[k] for k in ('phase','sequence','wall_seconds','CPU_seconds','RSS_bytes') if k in x}})
  if not rows or not fresh:break
  next_cursor=max(r['timestamp'] for r in rows)
  assert cursor is None or next_cursor>cursor,'Timestamp pagination ambiguous; refuse dispatch'
  cursor=next_cursor
 else:raise AssertionError('Log scan bound reached; no launch')
 assert latest>0 and 0<=time.time()-latest/1000<180,'No fresh original task production observation'
 assert not any(x.get('sequence')=='0087' for x in production),'0087 already has original task activity; preserve and reconcile first'
 assert production,'No original sequence progress evidence'
 proof={'at':datetime.datetime.now().astimezone().isoformat(),'task':TASK,'status':str(task.status),'source_sha256':submission['source_sha256'],'log_pages':pages,'log_events_seen':len(seen),'log_content_SHA256':hashlib.sha256('\n'.join(sorted(seen)).encode()).hexdigest(),'latest_log_timestamp':latest,'recent_production':production[-12:],'0087_activity_found':False,'task_mutated':False,'full46_original_ownership_preserved':True,'one_pilot_only_not_42_sequence_dispatch':True}
 save(out/'A100-original-task-preflight.json',proof)
 return proof

def gate112(out,plan):
 code='''import json,os,pathlib,shutil,subprocess,hashlib
r=pathlib.Path(REMOTE)
s=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (r/'execution-started.json').exists() and not (r/'human-authorization.json').exists()
assert s(r/'pilot0087_entry.py')==ENTRY and s(r/'pilot-plan.json')==PLAN
plan=json.loads((r/'pilot-plan.json').read_bytes())
for name,pin in plan['entry_files'].items():assert s(r/'entry'/name)==pin['sha256']
archive=r/'archives'/plan['source_task']/(plan['artifact']+'.tar.gz');assert archive.stat().st_size==plan['archive_bytes'] and s(archive)==plan['archive_sha256']
assert shutil.disk_usage(r).free>plan['planned_required_free_bytes']
mem={k:int(v.split()[0])*1024 for k,v in (s.split(':',1) for s in pathlib.Path('/proc/meminfo').read_text().splitlines()) if k in ('MemAvailable',)};assert mem['MemAvailable']>2*1024**3
image=json.loads(subprocess.check_output(['docker','image','inspect',plan['image_ID']],text=True))[0];assert image['Id']==plan['image_ID']
all_names=subprocess.check_output(['docker','ps','-a','--format','{{.Names}}'],text=True).splitlines();assert CONTAINER not in all_names
uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip();assert uuid=='GPU-68c03b8c-acc3-421c-0e7a-8da0bb9ad3fa'
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
print(json.dumps({'free_disk_bytes':shutil.disk_usage(r).free,'available_RAM_bytes':mem['MemAvailable'],'affinity_observed':sorted(os.sched_getaffinity(0)),'image_ID':image['Id'],'GPU_UUID':uuid,'all_staged_inputs_SHA_passed':True,'numeric_started':False,'caps_added':False,'container_created':False}))
'''
 prefix='REMOTE='+repr(REMOTE)+'\nENTRY='+repr(ENTRY_SHA)+'\nPLAN='+repr(PLAN_SHA)+'\nCONTAINER='+repr(CONTAINER)+'\n'
 proof=json.loads(ssh(prefix+code));save(out/'112-fresh-resource-and-input-preflight.json',proof);return proof

def validate_prepared_command(prepared,plan):
 expected=['docker','run','--detach','--name',CONTAINER,'--restart=no','--pull=never','--gpus','all','--network','none','--user','1000:1000','--env','PYTHONDONTWRITEBYTECODE=1','--mount','type=bind,src='+REMOTE+',dst=/numeric','--mount','type=bind,src=/home/lbin/rbf-teacher-source-load-restored-20261027T1246,dst=/frozen,readonly','--workdir','/numeric',plan['image_ID'],'python','/numeric/pilot0087_entry.py']
 assert prepared['entry_sha256']==ENTRY_SHA and prepared['plan_sha256']==PLAN_SHA and prepared['remote_root']==REMOTE
 assert prepared['command']==expected,'Prepared command differs from reviewed exact image, bindings or resource policy'
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--authorization',type=Path);a=ap.parse_args();assert not sys.flags.optimize
 out=a.output.absolute();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')) and not any(x.is_symlink() for x in (out,*out.parents));out.mkdir(exist_ok=False)
 plan,data,check,source_proof=validator();prepared=json.loads((P/'pilot0087-prepared/prepared-execution.json').read_bytes());assert prepared['entry_sha256']==ENTRY_SHA and prepared['plan_sha256']==PLAN_SHA and prepared['remote_root']==REMOTE
 cmd=validate_prepared_command(prepared,plan)
 save(out/'source-validator-proof.json',source_proof)
 gate_A100(out);gate112(out,plan)
 if a.authorization is None:
  save(out/'preflight-only.json',{'all_preflight_checks_passed':True,'numeric_started':False,'authorization_still_required':True,'A100_unchanged':True});print('Preflight passed; numerical work not launched.');return
 auth=json.loads(a.authorization.read_bytes());assert auth['approved'] is True and auth['scope']==SCOPE and auth['execution_count']==1 and auth['direct_human_reply'] and auth['entry_sha256']==ENTRY_SHA and auth['plan_sha256']==PLAN_SHA
 # Never create authorization from a previous source-load grant or infer it from host restoration.
 claim=P/'pilot0087-prepared/execution-requested.json';save(claim,{'at':datetime.datetime.now().astimezone().isoformat(),'authorization_sha256':sha(a.authorization),'entry_sha256':ENTRY_SHA,'plan_sha256':PLAN_SHA,'unknown_launch_outcome_requires_same_container_inspection':True,'no_automatic_retry':True})
 save(out/'human-authorization.json',auth)
 payload=json.dumps(auth,indent=2,allow_nan=False)+'\n'
 code='from pathlib import Path\np=Path('+repr(REMOTE+'/human-authorization.json')+')\nwith p.open("x") as f:f.write('+repr(payload)+')'
 ssh(code)
 assert cmd==validate_prepared_command(prepared,plan)
 # Detach exactly once. If SSH observation expires, inspect named container; never repeat this command.
 try:
  reply=subprocess.check_output(['ssh','-o','BatchMode=yes','lbin@10.100.35.112',shlex.join(cmd)],timeout=60).decode().strip()
  assert len(reply)==64 and all(c in '0123456789abcdef' for c in reply);save(out/'container-launch-receipt.json',{'container_ID':reply,'name':CONTAINER,'authorization_sha256':sha(a.authorization),'entry_sha256':ENTRY_SHA,'numeric_launched':True,'automatic_retry':False});print(json.dumps({'container_ID':reply,'numeric_launched':True,'A100_unchanged':True}))
 except BaseException as e:
  save(out/'launch-observation-failure-preserved.json',{'error_type':type(e).__name__,'launch_outcome':'unknown_until_same_named_container_inspected','automatic_retry':False});raise
if __name__=='__main__':main()
