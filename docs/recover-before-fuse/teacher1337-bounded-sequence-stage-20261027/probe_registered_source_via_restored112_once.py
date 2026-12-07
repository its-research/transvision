"""One4MiB read-only route observation. No credentials, local data upload or job mutation."""
from pathlib import Path
import datetime,hashlib,json,subprocess,time,urllib.parse
P=Path(__file__).resolve().parent
OUT=P/'restored112-small-range-once'
PARTIAL=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-original-rank-transport-20261027/rank6/replay-rank6.tar.gz.partial')
def main():
 assert not (OUT/'started.json').exists()
 meta=json.loads((P/'rank6-registered-source-live.json').read_bytes());assert meta['task_id']=='da292c8e4a084b689f8b1daedbc42cbd' and meta['bytes']==34284235654 and meta['sha256']=='129a4d691130fe0d07b5babc44c62e5a0101cbeccc4dcdd7c8499203322180bb'
 assert urllib.parse.urlsplit(meta['url']).netloc=='10.100.34.118:8081'
 size=4*1024**2
 with PARTIAL.open('rb') as f:prefix=f.read(size)
 assert len(prefix)==size;expected=hashlib.sha256(prefix).hexdigest()
 (OUT/'started.json').write_text(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'range':[0,size-1],'credentials_forwarded':False,'original_download_touched':False,'model_or_numeric_execution':False},indent=2)+'\n')
 remote='''import urllib.request,json,hashlib,time,socket
url=URL
size=SIZE
start=time.monotonic()
req=urllib.request.Request(url,headers={'Range':'bytes=0-'+str(size-1),'Accept-Encoding':'identity'})
try:
 with urllib.request.urlopen(req,timeout=15) as r:
  status=r.status;headers=dict(r.headers)
  if status!=206:raise RuntimeError('No range support; refuse full response')
  assert r.headers.get('Content-Range')=='bytes 0-'+str(size-1)+'/34284235654'
  raw=r.read(size+1);assert len(raw)==size
 elapsed=time.monotonic()-start
 print(json.dumps({'host':socket.gethostname(),'HTTP_status':status,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'read_wall_seconds':elapsed,'bytes_per_second':len(raw)/elapsed,'credentials_used':False,'disk_bytes_written':0,'source_data_uploaded':False,'model_or_GPU_execution':False}))
except BaseException as e:
 print(json.dumps({'error_type':type(e).__name__,'error':str(e),'wall_seconds':time.monotonic()-start,'credentials_used':False,'disk_bytes_written':0,'original_download_touched':False}))
 raise
'''
 code='URL='+repr(meta['url'])+'\nSIZE='+str(size)+'\n'+remote;start=time.monotonic()
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -'],input=code,text=True,capture_output=True,timeout=50)
 (OUT/'remote.stdout').write_text(r.stdout);(OUT/'remote.stderr').write_text(r.stderr)
 row=json.loads(r.stdout.splitlines()[-1]) if r.stdout.strip() else {};assert r.returncode==0 and row['bytes']==size and row['sha256']==expected
 with PARTIAL.open('rb') as f:assert hashlib.sha256(f.read(size)).hexdigest()==expected
 result={'at':datetime.datetime.now().astimezone().isoformat(),'observed_process_exit_code':r.returncode,'actual_registered_source':meta,'range':[0,size-1],'source_prefix_on_Mac_SHA':expected,'remote_observation':row,'SSH_request_end_to_end_seconds':time.monotonic()-start,'all4MiB_equal_to_original_live_download_prefix':True,'full_archive_SHA_accepted':False,'sustained_route_throughput_qualified':False,'original_download_stopped_or_restarted':False,'credentials_or_local_source_upload':False,'new_model_or_experiment_run':False}
 (OUT/'readback.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
