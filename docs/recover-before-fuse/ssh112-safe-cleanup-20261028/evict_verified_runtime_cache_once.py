"""Evict one fully verified, unused ClearML dataset cache; never touch its source."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent;out=P/'verified-runtime-cache-eviction.json';intent=P/'verified-runtime-cache-eviction-intent.json';assert not out.exists() and not intent.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
big=json.loads((P/'runtime-origin-full-readback.json').read_text());small=json.loads((P/'runtime-zstd-small-source-full-readback.json').read_text());urls=json.loads((P/'original-urls-full-readback.json').read_text());links=json.loads((P/'dataset-cache-link-and-open-scan.json').read_text())
assert big['actual_SSH_exit_code']==0 and big['final']['full_zip_and_member_and_local_sha_verified'] and big['final']['no_local_cache_deleted']
assert small['SSH_exit']==0 and json.loads(small['stdout'])['source_and_cache_fully_verified']
assert urls['SSH_exit']==0 and urls['final']['both_original_registered_urls_full_SHA_passed']
assert links['SSH_exit']==0 and not json.loads(links['stdout'])['links_to_cache'] and not json.loads(links['stdout'])['open_fds_seen']
small_data=json.loads(small['stdout']);payload={'big':big['final'],'small':small_data,'link_scan':json.loads(links['stdout']),'proof_sha256':{'big':sha(P/'runtime-origin-full-readback.json'),'small':sha(P/'runtime-zstd-small-source-full-readback.json'),'urls':sha(P/'original-urls-full-readback.json'),'links':sha(P/'dataset-cache-link-and-open-scan.json')}}
with intent.open('x') as f:json.dump({'at':datetime.now().astimezone().isoformat(),'scope':'one verified unused ClearML dataset cache directory','user_request':'清理112空间','source_must_remain_on_clearml':True,'proof_sha256':payload['proof_sha256'],'delete_other_data':False},f,indent=2);f.write('\n')
remote=r'''
import os,stat,json,subprocess,shutil,time
from pathlib import Path
payload=json.loads(__import__('sys').stdin.read());big=payload['big'];small=payload['small'];scan=payload['link_scan']
root=Path('/home/lbin/.clearml/cache/storage_manager/datasets/ds_ec8e1cc3b4f24196862ecab4688ffb28');parent=root.parent;runtime=root/'runtime';large=runtime/'resilient-v2x-runtime-a9112cf7.tar.zst';tiny=runtime/'zstd'
assert big['local_cache_path']==str(large) and small['local_path']==str(tiny) and big['full_zip_and_member_and_local_sha_verified'] and small['source_and_cache_fully_verified']
assert time.time()-scan['at']<600 and not scan['links_to_cache'] and not scan['open_fds_seen']
assert os.getuid()==1000 and root.is_dir() and runtime.is_dir() and not any(x.is_symlink() for x in (root,runtime,*root.parents))
assert set(os.listdir(root))=={'runtime'} and set(os.listdir(runtime))=={large.name,tiny.name}
assert not [x for x in os.listdir(parent) if x.startswith('.lock.') and root.name in x]
assert os.access(parent,os.W_OK) and os.access(runtime,os.W_OK)
def check_identity(path,expected):
 st=path.stat();assert stat.S_ISREG(st.st_mode) and not path.is_symlink()
 actual={'device':st.st_dev,'inode':st.st_ino,'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'owner_uid':st.st_uid,'links':st.st_nlink}
 assert actual==expected and st.st_uid==1000 and st.st_nlink==1
 return st
bigstat=check_identity(large,big['local_cache_identity']);smallstat=check_identity(tiny,small['identity'])
lsof=subprocess.run(['lsof','-n','+D',str(root)],capture_output=True,text=True,timeout=20);assert lsof.returncode==1 and not lsof.stdout.strip(),'cached files may be open'
ps=subprocess.run(['docker','ps','--format','{{.Names}}'],capture_output=True,text=True,timeout=15);assert ps.returncode==0
active=ps.stdout.splitlines();mounts=[]
for name in active:
 r=subprocess.run(['docker','inspect',name],capture_output=True,text=True,timeout=15);assert r.returncode==0
 for mount in json.loads(r.stdout)[0].get('Mounts',[]):
  source=mount.get('Source','')
  if source==str(root) or source.startswith(str(root)+'/') or str(root).startswith(source.rstrip('/')+'/'):
   mounts.append({'container':name,'source':source})
assert not mounts,'active container mounts intersect cache'
assert 'rbf-teacher1337-seq0060-original-numeric-20261028' in active
os.environ['CLEARML_FILES_HOST']='http://10.100.35.118:8081'
from clearml.backend_api.session import Session
from clearml.storage.helper import StorageHelper
s=Session();r=s.send_request('tasks','get_by_id',json={'task':'ec8e1cc3b4f24196862ecab4688ffb28'});r.raise_for_status();task=r.json()['data']['task'];assert task['status']=='completed'
for key,expected_size,expected_sha in [('data',5736691865,'dbf7efd937969b931985b577229c1cd4d79703202b26d3327b73bbdb712817f3'),('data_001',449892,'0a5acb3d36628afecc02b7030dfccdc5a121ab8112ea7ce6ad9c6f887d0d5afe')]:
 a=next(x for x in task['execution']['artifacts'] if x['key']==key);assert a['hash']==expected_sha and a['content_size']==expected_size
 assert StorageHelper.get(a['uri']).get_object_size_bytes(a['uri'],silence_errors=True)==expected_size
check_identity(large,big['local_cache_identity']);check_identity(tiny,small['identity'])
free_before=shutil.disk_usage('/home/lbin').free;tmp=parent/('.evict-verified-ec8e1cc3-20261028');assert not tmp.exists() and not tmp.is_symlink()
os.rename(root,tmp);deleted=[];errors=[]
try:
 for name in (tiny.name,large.name):
  p=tmp/'runtime'/name;st=p.stat();os.unlink(p);deleted.append({'name':name,'bytes':st.st_size,'allocated_bytes':st.st_blocks*512})
 os.rmdir(tmp/'runtime');os.rmdir(tmp)
except OSError as exc:errors.append(str(exc))
free_after=shutil.disk_usage('/home/lbin').free;after=subprocess.run(['docker','inspect','--format','{{.State.Status}}','rbf-teacher1337-seq0060-original-numeric-20261028'],capture_output=True,text=True,timeout=15)
print(json.dumps({'at':time.time(),'scope':str(root),'deleted_cache_files':deleted,'deleted_cache_allocated_bytes':sum(x['allocated_bytes'] for x in deleted),'errors':errors,'quarantine_remaining':tmp.exists(),'original_cache_path_remaining':root.exists(),'free_before_bytes':free_before,'free_after_bytes':free_after,'active_containers_before':active,'0060_after':after.stdout.strip() if after.returncode==0 else 'unknown','source_server_files_deleted':False,'other_data_deleted':False,'proof_sha256':payload['proof_sha256'],'lsof_warning':lsof.stderr[-500:]}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','/home/lbin/miniconda3/bin/python -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
record={'at':datetime.now().astimezone().isoformat(),'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'source_sha256':sha(Path(__file__))}
with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
assert r.returncode==0,r.stderr
v=json.loads(r.stdout);print(json.dumps({'path':str(out),'sha256':sha(out),'result':v},ensure_ascii=False))
