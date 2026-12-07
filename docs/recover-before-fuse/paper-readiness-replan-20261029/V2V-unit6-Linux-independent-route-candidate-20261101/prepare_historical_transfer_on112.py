"""Prepare scripts and exercise metadata rejection controls on112; no payload read."""
from pathlib import Path
import json,subprocess,shlex,base64
from stage_historical_sources_once import manifest
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import sys,json,base64,hashlib,importlib.util,copy,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/historical-transfer-source');root.mkdir(exist_ok=True)
files=[]
for name,encoded in p['sources'].items():
 b=base64.b64decode(encoded,validate=True);compile(b,name,'exec');q=root/name
 if q.exists():assert q.read_bytes()==b
 else:q.write_bytes(b)
 files.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
sys.path.insert(0,str(root));import stage_historical_sources_remote as mod
m=p['manifest'];mod.validate_manifest(m)
cases=[]
for section,key,val in [('archive','bytes',1),('archive','sha256','0'*64),('database','bytes',1),('database','sha256','0'*64),('database','member','../escape')]:
 bad=copy.deepcopy(m);bad[section][key]=val
 try:mod.validate_manifest(bad)
 except AssertionError:cases.append(section+'.'+key)
 else:raise AssertionError('Invalid manifest accepted')
for name in ['request','count','duplicate','escape','type','numeric','delete']:
 bad=copy.deepcopy(m)
 if name=='request':bad['request_id']='different'
 elif name=='count':bad['files'].pop()
 elif name=='duplicate':bad['files'][1]=dict(bad['files'][0])
 elif name=='escape':bad['files'][0]['path']='/tmp/escape'
 elif name=='type':bad['files'][0]['bytes']=True
 elif name=='numeric':bad['numeric_or_model_execution']=True
 elif name=='delete':bad['original_source_deleted']=True
 try:mod.validate_manifest(bad)
 except AssertionError:cases.append(name)
 else:raise AssertionError('Invalid scope accepted')
result=dict(at=datetime.datetime.now().astimezone().isoformat(),sources=files,manifest=m,manifest_sha256=hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest(),small_file_count=len(m['files']),small_file_bytes=sum(x['bytes'] for x in m['files']),archive_transport_bytes=m['archive']['bytes'],total_transport_bytes=sum(x['bytes'] for x in m['files'])+m['archive']['bytes'],selected_database_materialized_bytes=m['database']['bytes'],metadata_rejection_controls=cases,rejection_count=len(cases),original_source_payload_read=False,numeric_or_model_executed=False,Mac_computation=False,authorization_received=False,transfer_started=False)
print(json.dumps(result))
'''
payload=dict(manifest=manifest(),sources={n:base64.b64encode((D/n).read_bytes()).decode() for n in ['historical_archive_stream.py','stage_historical_sources_remote.py','stage_historical_sources_once.py']})
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
with (D/'historical-transfer-software-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
with (D/'historical-transfer-preparation-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
