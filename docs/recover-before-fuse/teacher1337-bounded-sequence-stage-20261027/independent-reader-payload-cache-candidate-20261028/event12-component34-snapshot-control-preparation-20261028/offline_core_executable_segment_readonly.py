"""Read ELF segment headers and fault bytes without executing or modifying a process."""
from pathlib import Path
from datetime import datetime
import hashlib,json,shlex,subprocess
P=Path(__file__).resolve().parent
out=P/'offline-core-fault-executable-segment-20261028.json'
assert not out.exists()
remote=r'''
import os,subprocess,tarfile,io,hashlib,json,struct
name='rbf-original1337-first0030-cache-numeric-20261028-numeric';core='/var/lib/apport/coredump/core._usr_bin_python3_12.1000.267459fb-faa7-4985-a6cd-286930c1db05.161498.9688920';address=0x5769d0;n=16
cp=subprocess.run(['docker','cp',name+':/usr/bin/python3.12','-'],capture_output=True,timeout=25);assert cp.returncode==0
f=tarfile.open(fileobj=io.BytesIO(cp.stdout));binary=f.extractfile(f.getmembers()[0]).read();digest=hashlib.sha256(binary).hexdigest();assert digest=='b119173f03ba8558b2ddf74044055c74e8ca83e2bea0a6e9d9f98f0bd9d88e67'
def sections(read):
 head=struct.unpack('<16sHHIQQQIHHHHHH',read(0,64));assert head[0][:6]==b'\x7fELF\x02\x01';phoff=head[5];size=head[9];num=head[10];assert size>=56 and num<100000
 return [struct.unpack('<IIQQQQQQ',read(phoff+i*size,56)) for i in range(num)]
progs=sections(lambda off,n:binary[off:off+n]);matches=[p for p in progs if p[0]==1 and p[3]<=address and address+n<=p[3]+p[5]];assert len(matches)==1
p=matches[0];fbytes=binary[p[2]+address-p[3]:p[2]+address-p[3]+n]
with open(core,'rb') as c:
 st=os.fstat(c.fileno());assert st.st_size==1759731712
 def read(off,n):c.seek(off);return c.read(n)
 rows=sections(read);corematch=[p for p in rows if p[0]==1 and p[3]<=address and address+n<=p[3]+p[6]];assert len(corematch)==1
 q=corematch[0];hasbytes=address+n<=q[3]+q[5];cbytes=read(q[2]+address-q[3],n) if hasbytes else None
print(json.dumps({'original_binary_sha256':digest,'address':hex(address),'rip':hex(0x5769d5),'binary_bytes_hex':fbytes.hex(),'core_segment':{'virtual_address':hex(q[3]),'mem_bytes':q[6],'file_bytes':q[5],'flags':q[1],'fault_window_in_core_file':hasbytes},'core_bytes_hex':cbytes.hex() if cbytes is not None else None,'core_bytes_equal_original':cbytes==fbytes if cbytes is not None else None,'core_mtime_ns':st.st_mtime_ns,'no_numeric_execution':True,'existing_tasks_modified':False,'no_remote_disk_files_created':True}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=40)
record={'at':datetime.now().astimezone().isoformat(),'actual_SSH_exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'collector_SHA':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
with out.open('x') as f:json.dump(record,f,indent=2);f.write('\n')
assert r.returncode==0,r.stderr
print(json.dumps({'path':str(out),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'result':json.loads(r.stdout)},ensure_ascii=False))
