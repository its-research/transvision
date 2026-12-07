"""Canonical section-start disassembly of exact original Python; no process attach."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent
out=P/'offline-original-binary-canonical-disassembly-20261028.json'
assert not out.exists()
remote=r'''
import os,subprocess,tarfile,io,hashlib,json,re
name='rbf-original1337-first0030-cache-numeric-20261028-numeric'
cp=subprocess.run(['docker','cp',name+':/usr/bin/python3.12','-'],capture_output=True,timeout=25);assert cp.returncode==0,cp.stderr[:300]
t=tarfile.open(fileobj=io.BytesIO(cp.stdout));binary=t.extractfile(t.getmembers()[0]).read();digest=hashlib.sha256(binary).hexdigest();assert digest=='b119173f03ba8558b2ddf74044055c74e8ca83e2bea0a6e9d9f98f0bd9d88e67'
fd=os.memfd_create('rbf_original_python_objdump',0);os.write(fd,binary);fpath='/proc/%d/fd/%d'%(os.getpid(),fd)
proc=subprocess.Popen(['objdump','-d','-w',fpath],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,pass_fds=(fd,))
lines=[];found=False
for line in proc.stdout:
 match=re.match(r'^\s*([0-9a-f]+):\s',line)
 if match:
  addr=int(match.group(1),16)
  if 0x576980<=addr<=0x576a20: lines.append(line.rstrip());found=True
  if found and addr>0x576a20:break
if proc.poll() is None:
 proc.terminate()
try:out,err=proc.communicate(timeout=5)
except subprocess.TimeoutExpired:proc.kill();out,err=proc.communicate()
os.close(fd)
assert found and lines
print(json.dumps({'original_interpreter_sha256':digest,'disassembly':lines,'source':'objdump -d from ELF section beginning','collector_terminated_after_bounded_window':True,'only_collector_process_stopped':True,'existing_tasks_modified':False,'numerical_execution':False,'no_remote_disk_files_created':True,'stderr_tail':err[-500:]}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=60)
record={'at':datetime.now().astimezone().isoformat(),'actual_SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'collector_SHA':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
assert r.returncode==0,r.stderr
v=json.loads(r.stdout);print(json.dumps({'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'result':v},ensure_ascii=False))
