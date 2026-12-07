"""Transport source; run synthetic gzip/tar rejection controls on112 only."""
from pathlib import Path
import json,subprocess,shlex,base64
D=Path(__file__).absolute().parent
remote=r'''
import sys,json,base64,tempfile,pathlib,types,hashlib,tarfile,io,gzip,datetime
p=json.load(sys.stdin);code=base64.b64decode(p['source'],validate=True);compile(code,'historical_archive_stream.py','exec')
module=types.ModuleType('historical_archive_stream');exec(compile(code,'historical_archive_stream.py','exec'),module.__dict__)
payload=b'controlled SQLite-shaped bytes; no real data'*300;name='complete-unit-0000/replay/sequence-0.sqlite'
def fixture(entries):
 raw=io.BytesIO()
 with tarfile.open(fileobj=raw,mode='w') as t:
  for path,data in entries:
   m=tarfile.TarInfo(path);m.size=len(data);t.addfile(m,io.BytesIO(data))
 return gzip.compress(raw.getvalue(),mtime=0)
raw=fixture([(name,payload),('complete-unit-0000/replay/plan.json',b'{}')])
base=dict(archive_bytes=len(raw),archive_sha=hashlib.sha256(raw).hexdigest(),member_name=name,member_bytes=len(payload),member_sha=hashlib.sha256(payload).hexdigest())
target=io.BytesIO();source=io.BytesIO(raw+b'NEXT-FRAMED-FILE')
proof=module.verify_archive_member(source,target,**base);assert target.getvalue()==payload and source.read()==b'NEXT-FRAMED-FILE'
cases=[]
for key,value in [('archive_bytes',len(raw)-1),('archive_bytes',len(raw)+1),('archive_sha','0'*64),('member_bytes',len(payload)+1),('member_sha','0'*64),('member_name','missing')]:
 args=dict(base);args[key]=value
 try:module.verify_archive_member(io.BytesIO(raw),io.BytesIO(),**args)
 except (AssertionError,EOFError,gzip.BadGzipFile,tarfile.ReadError):cases.append(key)
 else:raise AssertionError('Invalid stream accepted: '+key)
for label,altered in [('truncated',raw[:-5]),('CRC-corrupted',raw[:-8]+bytes([raw[-8]^1])+raw[-7:]),('unsafe-path',fixture([('../escape',b'bad'),(name,payload)])),('duplicate-member',fixture([(name,payload),(name,payload)]))]:
 args=dict(base,archive_bytes=len(altered),archive_sha=hashlib.sha256(altered).hexdigest())
 try:module.verify_archive_member(io.BytesIO(altered),io.BytesIO(),**args)
 except (AssertionError,EOFError,gzip.BadGzipFile,tarfile.ReadError):cases.append(label)
 else:raise AssertionError('Malformed gzip/tar accepted: '+label)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),worker_source_SHA256=hashlib.sha256(code).hexdigest(),valid_fixture_full_archive_and_member_SHA_passed=True,framed_next_file_bytes_not_consumed=True,rejection_controls=cases,rejection_count=len(cases),real_source_payload_read=False,source_transfer_authorized_or_started=False,numeric_or_model_executed=False,Mac_computation=False)
print(json.dumps(result))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(source=base64.b64encode((D/'historical_archive_stream.py').read_bytes()).decode())),capture_output=True,text=True,timeout=45)
with (D/'historical-stream-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f,indent=2)
assert r.returncode==0,r.stderr
with (D/'historical-stream-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
