"""Stream-verify an existing cached runtime and its registered source; no data copy."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shlex,subprocess,sys
P=Path(__file__).resolve().parent;progress=P/'runtime-origin-verification-progress.jsonl';error=P/'runtime-origin-verification-stderr.log';out=P/'runtime-origin-full-readback.json'
assert not any(p.exists() for p in (progress,error,out))
remote=r'''
import os,stat,hashlib,json,struct,time,zlib
from pathlib import Path
os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
from clearml.backend_api.session import Session
from clearml.storage.helper import StorageHelper
from urllib.parse import urlsplit,urlunsplit
expected_zip_sha='dbf7efd937969b931985b577229c1cd4d79703202b26d3327b73bbdb712817f3';expected_zip_bytes=5736691865
expected_raw_sha='1d58e605cc6ef8c467c739ecd8837c18cf7458c58cda9c17d8f230213d0966e7';expected_raw_bytes=5740702308
expected_name='runtime/resilient-v2x-runtime-a9112cf7.tar.zst'
cache=Path('/home/lbin/.clearml/cache/storage_manager/datasets/ds_ec8e1cc3b4f24196862ecab4688ffb28')/expected_name
assert cache.is_file() and not any(x.is_symlink() for x in (cache,*cache.parents))
st=cache.stat();assert stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid()==1000 and st.st_nlink==1 and st.st_size==expected_raw_bytes
identity={'device':st.st_dev,'inode':st.st_ino,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'owner_uid':st.st_uid,'links':st.st_nlink}
s=Session();r=s.send_request('tasks','get_by_id',json={'task':'ec8e1cc3b4f24196862ecab4688ffb28'});r.raise_for_status();j=r.json();assert j['meta']['result_code']==200
t=j['data']['task'];metadata=json.loads(t['comment']);a=next(x for x in t['execution']['artifacts'] if x['key']=='data')
assert t['status']=='completed' and metadata['archive_sha256']==expected_raw_sha and metadata['archive_bytes']==expected_raw_bytes and metadata['archive_path']==expected_name
assert a['hash']==expected_zip_sha and a['content_size']==expected_zip_bytes
u=urlsplit(a['uri']);url=urlunsplit((u.scheme,'10.100.34.118:8081',u.path,u.query,u.fragment));h=StorageHelper.get(url);obj=h.get_object(url)
start=time.monotonic();response=h._driver._get_download_object(obj);zip_hash=hashlib.sha256();raw_hash=hashlib.sha256();zip_n=raw_n=0;compressed_remaining=None;decompressor=None;raw_crc=0;next_log=512*1024**2;header_done=False
try:
 for chunk in response.iter_content(chunk_size=4*1024**2):
  if not chunk:continue
  zip_hash.update(chunk);zip_n+=len(chunk);assert zip_n<=expected_zip_bytes
  if not header_done:
   assert len(chunk)>=30 and chunk[:4]==b'PK\x03\x04'
   sig,ver,flags,method,mt,md,crc,cs,us,nl,el=struct.unpack('<IHHHHHIIIHH',chunk[:30]);assert flags==0 and method==8 and len(chunk)>=30+nl+el
   name=chunk[30:30+nl].decode();extra=chunk[30+nl:30+nl+el];assert name==expected_name and cs==us==0xffffffff
   pos=0;zip64=None
   while pos<len(extra):
    tag,size=struct.unpack_from('<HH',extra,pos);pos+=4;value=extra[pos:pos+size];pos+=size
    if tag==1:zip64=struct.unpack('<QQ',value[:16])
   assert zip64 and zip64[0]==expected_raw_bytes and zip64[1]==5736691559
   compressed_remaining=zip64[1];decompressor=zlib.decompressobj(-15);data=chunk[30+nl+el:];header_crc=crc;header_done=True
  else:data=chunk
  take=min(len(data),compressed_remaining)
  if take:
   output=decompressor.decompress(data[:take]);compressed_remaining-=take;raw_n+=len(output);assert raw_n<=expected_raw_bytes
   raw_hash.update(output);raw_crc=zlib.crc32(output,raw_crc)
  if zip_n>=next_log:
   print(json.dumps({'phase':'registered_zip_stream','bytes':zip_n,'expected_bytes':expected_zip_bytes,'seconds':time.monotonic()-start}),flush=True);next_log+=512*1024**2
finally:response.close()
assert header_done and compressed_remaining==0 and decompressor.eof and not decompressor.unused_data and not decompressor.unconsumed_tail
last=decompressor.flush();raw_hash.update(last);raw_crc=zlib.crc32(last,raw_crc);raw_n+=len(last)
assert zip_n==expected_zip_bytes and zip_hash.hexdigest()==expected_zip_sha
assert raw_n==expected_raw_bytes and raw_hash.hexdigest()==expected_raw_sha and raw_crc==header_crc
print(json.dumps({'phase':'registered_archive_and_member_verified','zip_bytes':zip_n,'member_bytes':raw_n,'seconds':time.monotonic()-start}),flush=True)
local=hashlib.sha256();local_n=0;next_log=512*1024**2
with cache.open('rb') as f:
 fs=os.fstat(f.fileno());assert fs.st_dev==st.st_dev and fs.st_ino==st.st_ino
 for chunk in iter(lambda:f.read(4*1024**2),b''):
  local.update(chunk);local_n+=len(chunk)
  if local_n>=next_log:print(json.dumps({'phase':'local_cache_sha','bytes':local_n,'expected_bytes':expected_raw_bytes,'seconds':time.monotonic()-start}),flush=True);next_log+=512*1024**2
 fs2=os.fstat(f.fileno())
end=cache.stat();assert (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(fs2.st_dev,fs2.st_ino,fs2.st_size,fs2.st_mtime_ns)==(end.st_dev,end.st_ino,end.st_size,end.st_mtime_ns)
assert local_n==expected_raw_bytes and local.hexdigest()==expected_raw_sha
print(json.dumps({'phase':'verified','registered_task':'ec8e1cc3b4f24196862ecab4688ffb28','registered_zip_sha256':expected_zip_sha,'registered_zip_bytes':zip_n,'registered_member_name':expected_name,'registered_member_sha256':raw_hash.hexdigest(),'registered_member_bytes':raw_n,'member_crc32':raw_crc,'local_cache_path':str(cache),'local_cache_sha256':local.hexdigest(),'local_cache_bytes':local_n,'local_cache_identity':identity,'full_zip_and_member_and_local_sha_verified':True,'source_retained_on_clearml':True,'no_local_cache_deleted':True,'no_large_copy_created':True,'existing_tasks_modified':False,'elapsed_seconds':time.monotonic()-start}),flush=True)
'''
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3','lbin@10.100.35.112','/home/lbin/miniconda3/bin/python -c '+shlex.quote(remote)]
last=None
with progress.open('x') as log,error.open('x') as err:
 proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
 for line in proc.stdout:
  log.write(line);log.flush()
  try:last=json.loads(line)
  except json.JSONDecodeError:continue
  print(json.dumps(last,ensure_ascii=False),flush=True)
 rc=proc.wait()
record={'at':datetime.now().astimezone().isoformat(),'actual_SSH_exit_code':rc,'final':last,'progress_path':str(progress),'stderr_path':str(error),'source_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'automatic_retry':False}
with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
if rc or not last or last.get('phase')!='verified':raise RuntimeError('full source verification did not pass; keep cache')
print(json.dumps({'proof_path':str(out),'proof_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'registered_and_cache_bytes_fully_verified':True}),flush=True)
