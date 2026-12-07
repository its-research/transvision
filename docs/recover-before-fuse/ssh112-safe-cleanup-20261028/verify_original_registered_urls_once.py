"""Verify both dataset artifact URLs exactly as registered, no data copy."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent;progress=P/'original-urls-verification-progress.jsonl';error=P/'original-urls-verification-stderr.log';out=P/'original-urls-full-readback.json';assert not any(p.exists() for p in (progress,error,out))
remote=r'''
import os,hashlib,json,time
os.environ['CLEARML_FILES_HOST']='http://10.100.35.118:8081'
from clearml.backend_api.session import Session
from clearml.storage.helper import StorageHelper
s=Session();r=s.send_request('tasks','get_by_id',json={'task':'ec8e1cc3b4f24196862ecab4688ffb28'});r.raise_for_status();t=r.json()['data']['task'];expected={'data':(5736691865,'dbf7efd937969b931985b577229c1cd4d79703202b26d3327b73bbdb712817f3'),'data_001':(449892,'0a5acb3d36628afecc02b7030dfccdc5a121ab8112ea7ce6ad9c6f887d0d5afe')};results=[]
for key in ('data','data_001'):
 a=next(x for x in t['execution']['artifacts'] if x['key']==key);size,digest=expected[key];assert a['content_size']==size and a['hash']==digest and a['uri'].startswith('http://10.100.35.118:8081/')
 h=StorageHelper.get(a['uri']);resp=h._driver._get_download_object(h.get_object(a['uri']));total=0;hs=hashlib.sha256();next_log=1024**3;start=time.monotonic()
 try:
  for block in resp.iter_content(chunk_size=4*1024**2):
   if not block:continue
   hs.update(block);total+=len(block);assert total<=size
   if total>=next_log:print(json.dumps({'phase':'registered_original_url','key':key,'bytes':total,'expected_bytes':size,'seconds':time.monotonic()-start}),flush=True);next_log+=1024**3
 finally:resp.close()
 assert total==size and hs.hexdigest()==digest;results.append({'key':key,'bytes':total,'sha256':digest})
print(json.dumps({'phase':'verified','both_original_registered_urls_full_SHA_passed':True,'artifacts':results,'no_data_written':True,'existing_tasks_modified':False}),flush=True)
'''
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3','lbin@10.100.35.112','/home/lbin/miniconda3/bin/python -c '+shlex.quote(remote)];last=None
with progress.open('x') as log,error.open('x') as err:
 proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
 for line in proc.stdout:
  log.write(line);log.flush()
  try:last=json.loads(line)
  except json.JSONDecodeError:continue
  print(json.dumps(last),flush=True)
 rc=proc.wait()
record={'at':datetime.now().astimezone().isoformat(),'SSH_exit':rc,'final':last,'progress_path':str(progress),'stderr_path':str(error),'automatic_retry':False}
with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
if rc or not last or last.get('phase')!='verified':raise RuntimeError('original URLs not fully verified; keep cache')
print(json.dumps({'proof_path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'both_original_urls_verified':True}),flush=True)
