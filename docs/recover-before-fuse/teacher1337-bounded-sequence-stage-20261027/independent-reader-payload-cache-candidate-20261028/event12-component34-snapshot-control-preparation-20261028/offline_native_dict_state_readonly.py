"""Read a preserved core using the SHA-bound original interpreter; no process attach."""
from pathlib import Path
from datetime import datetime
import base64,hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent
out=P/'offline-native-dict-state-readonly-20261028.json'
assert not out.exists()
remote=r'''
import os,subprocess,tarfile,io,hashlib,json
name='rbf-original1337-first0030-cache-numeric-20261028-numeric'
core='/var/lib/apport/coredump/core._usr_bin_python3_12.1000.267459fb-faa7-4985-a6cd-286930c1db05.161498.9688920'
st=os.stat(core);assert st.st_size==1759731712
cp=subprocess.run(['docker','cp',name+':/usr/bin/python3.12','-'],capture_output=True,timeout=25);assert cp.returncode==0,cp.stderr[:300]
t=tarfile.open(fileobj=io.BytesIO(cp.stdout));member=t.getmembers()[0];binary=t.extractfile(member).read();digest=hashlib.sha256(binary).hexdigest();assert digest=='b119173f03ba8558b2ddf74044055c74e8ca83e2bea0a6e9d9f98f0bd9d88e67'
fd=os.memfd_create('rbf_original_python',0);os.write(fd,binary);fpath='/proc/%d/fd/%d'%(os.getpid(),fd)
commands=['set pagination off','info registers rax rdi rdx rsi rip rsp rbp eflags','p/x &PyDict_Type','x/8gx $rdi','x/6gx $rax','p/x *((unsigned long*)$rdi+1)','p/x *((unsigned long*)$rdi+4)','p/x *((unsigned long*)$rdi+5)','p $_siginfo','bt 8']
cmd=['gdb','-nx','-nh','--batch','-iex','set auto-load off','-iex','set debuginfod enabled off','-iex','set sysroot /nonexistent']
for c in commands:cmd+=['-ex',c]
cmd += [fpath,core]
g=subprocess.run(cmd,capture_output=True,text=True,timeout=40,pass_fds=(fd,))
os.close(fd)
print(json.dumps({'gdb_exit_code':g.returncode,'gdb_stdout':g.stdout,'gdb_stderr_tail':g.stderr[-3000:],'exact_binary_sha256':digest,'core_bytes':st.st_size,'core_mtime_ns':st.st_mtime_ns,'previous_core_sha256_not_recomputed':'daa6644c63560fe2148b93f0e35ddd737143d91a16a9dfdd3a481d2402d8bb60','no_target_process_attached':True,'no_numeric_execution':True,'no_remote_disk_files_created':True,'existing_tasks_modified':False}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=55)
record={'at':datetime.now().astimezone().isoformat(),'actual_SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'collector_SHA':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
assert r.returncode==0,r.stderr
v=json.loads(r.stdout);assert v['gdb_exit_code']==0
print(json.dumps({'record_path':str(out),'record_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'gdb_exit_code':v['gdb_exit_code'],'gdb_stdout':v['gdb_stdout'][-6000:],'gdb_stderr_tail':v['gdb_stderr_tail'][-600:]}))
