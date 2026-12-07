"""Remove only the user's reproducible pip HTTP download cache, once."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent;out=P/'user-pip-http-cache-cleanup.json';assert not out.exists()
remote=r'''
import os,stat,shutil,json,subprocess,time
root='/home/lbin/.cache/pip/http-v2';uid=os.getuid();assert uid==1000
assert os.path.isdir(root) and not os.path.islink(root) and os.stat(root).st_uid==uid and os.access(root,os.W_OK)
container='rbf-teacher1337-seq0060-original-numeric-20261028'
def state():
 r=subprocess.run(['docker','inspect','--format','{{.State.Status}}',container],capture_output=True,text=True,timeout=10)
 return {'exit':r.returncode,'state':r.stdout.strip()}
before_state=state();assert before_state=={'exit':0,'state':'running'}
active=[]
for pid in os.listdir('/proc'):
 if not pid.isdigit() or int(pid) in (os.getpid(),os.getppid()):continue
 try:
  tokens=[x.decode(errors='replace') for x in open('/proc/'+pid+'/cmdline','rb').read().split(b'\0') if x]
  if not tokens:continue
  base=os.path.basename(tokens[0]);direct=base in ('pip','pip3','pip3.12') and any(x in ('install','download','wheel','cache') for x in tokens[1:]);module=any(tokens[i]=='-m' and tokens[i+1]=='pip' for i in range(len(tokens)-1))
  if direct or module:active.append({'pid':int(pid),'comm':open('/proc/'+pid+'/comm').read().strip()})
 except (OSError,PermissionError):pass
assert not active,'pip process is active'
l=subprocess.run(['lsof','-n','+D',root],capture_output=True,text=True,timeout=20)
assert l.returncode==1 and not l.stdout.strip(),'cache has open files or lsof failed'
before=shutil.disk_usage('/home/lbin').free;removed=[];errors=[]
for base,dirs,files,fd in os.fwalk(root,topdown=False,follow_symlinks=False):
 for name in files:
  try:
   s=os.stat(name,dir_fd=fd,follow_symlinks=False)
   if not stat.S_ISREG(s.st_mode) or s.st_uid!=uid or s.st_nlink!=1:errors.append({'path':os.path.join(base,name),'error':'not single-link user-owned regular cache file'});continue
   os.unlink(name,dir_fd=fd);removed.append({'path':os.path.join(base,name),'logical_bytes':s.st_size,'allocated_bytes':s.st_blocks*512})
  except OSError as e:errors.append({'path':os.path.join(base,name),'error':str(e)})
 for name in dirs:
  try:
   s=os.stat(name,dir_fd=fd,follow_symlinks=False)
   if stat.S_ISDIR(s.st_mode) and s.st_uid==uid:os.rmdir(name,dir_fd=fd)
  except OSError:pass
after=shutil.disk_usage('/home/lbin').free;after_state=state()
print(json.dumps({'at':time.time(),'scope':root,'removed_count':len(removed),'removed_allocated_bytes':sum(x['allocated_bytes'] for x in removed),'removed':removed,'errors':errors,'free_before_bytes':before,'free_after_bytes':after,'active_pip_processes':active,'lsof_no_open_files':True,'lsof_warnings':l.stderr[-600:],'0060_before':before_state,'0060_after':after_state,'source_datasets_models_images_and_experiment_files_deleted':False,'other_cache_roots_modified':False}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=40)
a={'at':datetime.now().astimezone().isoformat(),'SSH_exit':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'cleanup_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with out.open('x') as f:json.dump(a,f,indent=2);f.write('\n')
assert r.returncode==0,r.stderr
v=json.loads(r.stdout);print(json.dumps({'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'result':v},ensure_ascii=False))
