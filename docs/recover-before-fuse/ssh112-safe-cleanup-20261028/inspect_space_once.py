"""Read-only disk inventory; no deletion, mount changes or job control."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent;out=P/'readonly-inventory.json';assert not out.exists()
remote=r'''
import os,shutil,json,subprocess,time
roots=['/home/lbin/Desktop','/home/lbin/.cache','/home/lbin/.clearml','/home/lbin/.local/share/Trash']
result={'at':time.time(),'root_disk':shutil.disk_usage('/home/lbin')._asdict(),'directories':{},'read_only':True,'deleted':False,'jobs_modified':False}
for root in roots:
 if not os.path.exists(root):result['directories'][root]={'exists':False};continue
 try:r=subprocess.run(['du','-x','-B1','--max-depth=2',root],capture_output=True,text=True,timeout=40);code=r.returncode;raw=r.stdout;err=r.stderr[-1000:];timed=False
 except subprocess.TimeoutExpired as e:code=None;raw=(e.stdout or b'').decode() if isinstance(e.stdout,bytes) else (e.stdout or '');err='bounded inventory timed out';timed=True
 entries=[]
 for line in raw.splitlines():
  try:n,p=line.split('\t',1);entries.append({'path':p,'bytes':int(n)})
  except (ValueError,TypeError):pass
 result['directories'][root]={'exit_code':code,'timed_out':timed,'largest':sorted(entries,key=lambda x:x['bytes'],reverse=True)[:45],'stderr':err}
for name,cmd in [('containers',['docker','ps','-a','--format','{{.Names}}\t{{.Status}}']),('docker_usage',['docker','system','df'])]:
 try:r=subprocess.run(cmd,capture_output=True,text=True,timeout=15);result[name]={'exit_code':r.returncode,'stdout':r.stdout[-5000:],'stderr':r.stderr[-500:]}
 except subprocess.TimeoutExpired:result[name]={'timed_out':True}
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=180)
record={'at':datetime.now().astimezone().isoformat(),'actual_SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'inventory_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
print(json.dumps({'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'result':v},ensure_ascii=False))
