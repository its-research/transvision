"""Collect one terminal diagnostic report, all source and saved-byte SHA on112."""
from pathlib import Path
import base64,json,subprocess,shlex
from clearml.backend_api.session import Session
D=Path(__file__).absolute().parent;OUT=D/'storage-probe-General-repair-terminal-readback'
TID='c2139c3047184aceab0c7dfa008def9a';s=Session()
r=s.send_request('tasks','get_by_id',json={'task':TID});r.raise_for_status();v=r.json();assert v['meta']['result_code']==200;t=v['data']['task']
if t['status'] not in ('completed','failed','stopped'):
 print(json.dumps(dict(held=True,task=TID,status=t['status'],new_collection_attempt_started=False)));raise SystemExit(0)
assert not OUT.exists(),'Preserve original collection; no automatic retry'
if t['status']!='completed':
 OUT.mkdir();(OUT/'terminal-failed-task-metadata.json').write_text(json.dumps(t,indent=2)+'\n');print(json.dumps(dict(task=TID,status=t['status'],capacity_result_qualified=False,preserved_metadata=True)));raise SystemExit(0)
REMOTE=r'''
import sys,json,base64,hashlib,urllib.request
p=json.load(sys.stdin);t=p['task'];assert t['id']=='c2139c3047184aceab0c7dfa008def9a' and t['status']=='completed'
assert hashlib.sha256(t['script']['diff'].encode()).hexdigest()=='c33ae76106981e935303150b4208a749f3bc53bf4823965384aa1b161b8f1915'
rows=[x for x in t['execution']['artifacts'] if x['key']=='readonly-byte-capacity'];assert len(rows)==1;a=rows[0]
uri=a['uri'];assert uri.startswith('http://10.100.34.118:8081/');assert 0<a['content_size']<1024**2
req=urllib.request.Request(uri,headers={'Authorization':'Bearer '+p['token']})
with urllib.request.urlopen(req,timeout=60) as response:raw=response.read(1024**2+1)
assert len(raw)==a['content_size'] and hashlib.sha256(raw).hexdigest()==a['hash'];report=json.loads(raw)
assert report['task_id']==t['id'] and report['authorized_scope']=='ubuntu26-2_readonly_storage_capacity_once'
assert report['original_storage_contract_unchanged'] is True
assert report['required_free_bytes_before_transfer']==22251650133+2*42196000768+8589934592
assert type(report['available_bytes']) is int and type(report['byte_capacity_passed']) is bool
assert report['byte_capacity_passed']==(report['available_bytes']>=report['required_free_bytes_before_transfer'])
assert report['byte_capacity_only'] is True and report['full_environment_or_physical_GPU_admitted'] is False
assert report['source_bytes_verified'] is False and report['numerical_acceptance'] is False
assert report['signals_sent']==report['files_created']==0 and report['resource_limits_changed'] is False
print(json.dumps(dict(raw_b64=base64.b64encode(raw).decode(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),report=report,registered_original_SHA_size_passed=True,all_SHA_on112=True)))
'''
request=dict(task=t,token=s.add_auth_headers({})['Authorization'].split(' ',1)[1])
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(request),capture_output=True,text=True)
OUT.mkdir()
(OUT/'task-terminal-metadata.json').write_text(json.dumps(t,indent=2)+'\n')
if r.returncode:
 (OUT/'collection-failure.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr,automatic_retry=False),indent=2)+'\n');raise RuntimeError(r.stderr)
x=json.loads(r.stdout);saved=OUT/'readonly-byte-capacity.json';saved.write_bytes(base64.b64decode(x.pop('raw_b64'),validate=True))
code="import sys,json,base64,hashlib;p=json.load(sys.stdin);b=base64.b64decode(p['raw_b64'],validate=True);assert len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256'];print(json.dumps(dict(saved_bytes_complete_SHA_on112=True,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())))"
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(dict(raw_b64=base64.b64encode(saved.read_bytes()).decode(),bytes=x['bytes'],sha256=x['sha256'])),capture_output=True,text=True)
assert r.returncode==0,r.stderr
x['saved_bytes_readback']=json.loads(r.stdout);(OUT/'complete-readback.json').write_text(json.dumps(x,indent=2)+'\n')
print(json.dumps(x,ensure_ascii=False))
