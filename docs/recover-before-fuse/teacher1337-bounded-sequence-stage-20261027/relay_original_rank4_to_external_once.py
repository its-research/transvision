"""First rank4 archive copy to Mac external storage via112, no remote payload disk.

Source bytes only. Preserve source, current downloads, failures and numerical jobs.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,shlex,shutil,subprocess,time,urllib.parse
B=Path('/Volumes/Data/test/recover-before-fuse')
P=Path(__file__).resolve().parent
INDEX=B/'teacher1337-metadata-revalidation-20261023/current-original-artifact-and-phase-index-20261025/index.json'
OUT=B/'teacher1337-original-rank-transport-20261028/rank4'
SOURCE=P/'rank2-sequence0084-original-source-preparation'
SIZE=67082228644
SHA='85fd64d0463f114632ef6b72c934610e9cb23c2fbe2e0fcbe3ad515d91b254be'
REMOTE=r'''
from pathlib import Path
import hashlib,json,shutil,sys,urllib.request,urllib.parse,time
p=json.load(sys.stdin);u=urllib.parse.urlsplit(p['url'])
assert u.scheme=='http' and u.netloc=='10.100.34.118:8081' and not u.username and not u.password and not u.query and not u.fragment
assert p['bytes']==67082228644 and p['sha256']=='85fd64d0463f114632ef6b72c934610e9cb23c2fbe2e0fcbe3ad515d91b254be'
assert {k.lower() for k in p['headers']}=={'authorization'}
mem={x.split(':')[0]:int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines()}
assert mem['MemAvailable']>8*1024**3 and shutil.disk_usage('/home/lbin').free>8*1024**3
print(json.dumps({'phase':'relay_resource_admission','at':time.time(),'MemAvailable':mem['MemAvailable'],'remote_disk_free':shutil.disk_usage('/home/lbin').free,'remote_payload_files_created':False,'CPU_RAM_affinity_BLAS_CUDA_caps_added':False,'GPU_used':False,'numeric_execution':False}),file=sys.stderr,flush=True)
class NoRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,hdrs,newurl):return None
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
request=urllib.request.Request(p['url'],headers=dict(p['headers'],**{'Accept-Encoding':'identity'}))
h=hashlib.sha256();count=0
try:
 with opener.open(request,timeout=120) as response:
  assert response.status==200 and int(response.headers['Content-Length'])==p['bytes']
  assert response.headers.get('Content-Encoding','identity')=='identity'
  for block in iter(lambda:response.read(1024**2),b''):
   count+=len(block);assert count<=p['bytes'];h.update(block);sys.stdout.buffer.write(block)
  sys.stdout.buffer.flush()
 assert count==p['bytes'] and h.hexdigest()==p['sha256']
 print(json.dumps({'phase':'relay_original_archive_complete','bytes':count,'sha256':h.hexdigest(),'remote_payload_files_created':False,'automatic_retry':False}),file=sys.stderr,flush=True)
except BaseException as e:
 print(json.dumps({'phase':'relay_failed_preserved','error_type':type(e).__name__,'bytes':count,'automatic_retry':False}),file=sys.stderr,flush=True)
 raise SystemExit(1)
'''
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def save(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')
def now():return datetime.datetime.now().astimezone().isoformat()
def preflight():
 assert not __import__('sys').flags.optimize
 checks=json.loads((P/'rank4-relay-integrity-control-checks.json').read_bytes())
 assert checks['checks_passed']==8 and checks['production_entry_sha256']==sha(__file__)
 assert sha(INDEX)=='c790f27d1b5637196f7bc4eb75435bda002bc0870c74407517abe227817d0cf9'
 index=json.loads(INDEX.read_bytes());row=next(r for r in index['registered_archives'] if r['rank']==4)
 assert row['registered_bytes']==SIZE and row['registered_sha256']==SHA
 assert not OUT.exists() and not any(q.is_symlink() for q in (OUT,*OUT.parents))
 assert shutil.disk_usage(B).free>SIZE+120*1024**3
 terminal=SOURCE/'complete-rank2-sequence0084-source-readback-observed-exit.json'
 if not terminal.exists():return {'ready':False,'reason':'current0084 source/readback still active; preserve it','new_transport_started':False}
 assert json.loads(terminal.read_bytes())['observed_collector_exit_code']==0
 return {'ready':True,'archive_bytes':SIZE,'archive_sha256':SHA,'external_free_bytes':shutil.disk_usage(B).free,'remote_payload_disk_bytes':0,'numeric_execution':False}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args();gate=preflight()
 if a.preflight_only or not gate['ready']:print(json.dumps(gate));return
 from clearml import Task
 from clearml.backend_api.session import Session
 task=Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd');task.reload();assert str(task.status)=='completed';artifact=task.artifacts['replay-rank4'];assert artifact.size==SIZE and artifact.hash==SHA
 url=artifact.url.replace('10.100.35.118:8081','10.100.34.118:8081');u=urllib.parse.urlsplit(url);assert u.scheme=='http' and u.netloc=='10.100.34.118:8081' and not u.query and not u.fragment
 headers=Session().add_auth_headers({});assert {k.lower() for k in headers}=={'authorization'}
 OUT.mkdir(parents=True);save(OUT/'relay-first-copy-once.json',{'at':now(),'source_task':task.id,'rank':4,'expected_bytes':SIZE,'expected_sha256':SHA,'entry_sha256':sha(__file__),'old_rank0_rank1_downloads_untouched':True,'credential_values_persisted':False,'remote_payload_disk_bytes':0,'numeric_execution':False,'automatic_retry':False})
 payload={'url':url,'headers':headers,'bytes':SIZE,'sha256':SHA};count=0;h=hashlib.sha256();start=time.monotonic();last=start;partial=OUT/'replay-rank4.tar.gz.partial'
 try:
  with (OUT/'SSH-relay-controls.log').open('xb') as controls:
   child=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=controls)
   child.stdin.write(json.dumps(payload).encode());child.stdin.close()
   with partial.open('xb') as dest:
    for block in iter(lambda:child.stdout.read(1024**2),b''):
     count+=len(block);assert count<=SIZE;assert shutil.disk_usage(B).free>120*1024**3+len(block)
     h.update(block);dest.write(block)
     if time.monotonic()-last>=30:
      print(json.dumps({'at':now(),'phase':'same_rank4_source_relay','bytes':count,'expected_bytes':SIZE,'wall_seconds':time.monotonic()-start,'numeric_execution':False}),flush=True);last=time.monotonic()
   code=child.wait()
  save(OUT/'relay-observed-exit.json',{'at':now(),'SSH_observed_exit_code':code,'bytes':count,'received_sha256':h.hexdigest(),'automatic_retry':False})
  assert code==0 and count==SIZE and h.hexdigest()==SHA and partial.stat().st_size==SIZE and sha(partial)==SHA
  task.reload();artifact=task.artifacts['replay-rank4'];assert str(task.status)=='completed' and artifact.size==SIZE and artifact.hash==SHA
  complete=OUT/'replay-rank4.tar.gz';assert not complete.exists();partial.rename(complete)
  save(OUT/'complete-original-rank4-archive-full-SHA-readback.json',{'at':now(),'source_task':task.id,'rank':4,'path':str(complete),'bytes':SIZE,'sha256':SHA,'whole_stream_and_local_reread_SHA_equal':True,'registered_before_after_equal':True,'actual_SSH_exit_code':code,'all42_member_validation_still_required':True,'remote_payload_disk_bytes':0,'credential_values_persisted':False,'numeric_execution':False,'full46_accepted':False,'automatic_retry':False,'source_deleted':False})
  print(json.dumps({'complete_archive_saved':str(complete),'whole_original_SHA_passed':True,'all42_member_validation_still_required':True,'numeric_execution':False}),flush=True)
 except BaseException as e:
  save(OUT/'failed-source-copy-preserved.json',{'at':now(),'error_type':type(e).__name__,'partial_bytes':count,'automatic_retry':False,'source_deleted':False,'numeric_execution':False});raise
if __name__=='__main__':main()
