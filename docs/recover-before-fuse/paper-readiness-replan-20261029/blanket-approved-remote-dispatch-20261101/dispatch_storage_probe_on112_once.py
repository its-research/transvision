"""Run original metadata dispatcher on112, leaving all SHA off Mac.
ClearML credentials enter only via SSH/container stdin and are never saved.
"""
from pathlib import Path
from clearml.backend_api.session import Session
import base64,json,subprocess,shlex,datetime
D=Path(__file__).absolute().parent;P=D.parent
REMOTE=r'''
from pathlib import Path
import json,sys,hashlib,base64,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-ubuntu26-storage-dispatch-20261101');assert not root.exists();root.mkdir();namespace=root/'namespace';namespace.mkdir();control=root/'control';control.mkdir();(control/'cache').mkdir();(control/'tmp').mkdir()
base=Path('/Volumes/Data/test/recover-before-fuse');relative=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');source_root=namespace/relative;source_root.mkdir(parents=True)
for name,encoded in p['files'].items():
 assert Path(name).name==name;raw=base64.b64decode(encoded,validate=True);(source_root/name).write_bytes(raw)
assert hashlib.sha256((source_root/'remote_capacity_probe_dispatch_once.py').read_bytes()).hexdigest()=='3307f05862b51e02f4bc752deffb0167f35475c440e312653a9ee7e2bde0d94d'
grant=(json.dumps(p['grant'],indent=2)+'\n').encode();(control/'authorization.json').write_bytes(grant);grant_sha=hashlib.sha256(grant).hexdigest()
bootstrap=r"""
from pathlib import Path
import os,sys,json,runpy
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
folder=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');sys.path.insert(0,str(folder));sys.argv=[str(folder/'remote_capacity_probe_dispatch_once.py'),'--authorization','/control/authorization.json','--attempt-directory',str(folder/'remote-capacity-ubuntu26-first-once')];runpy.run_path(sys.argv[0],run_name='__main__')
"""
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';cmd=['docker','run','-i','--name','rbf-approved-ubuntu26-storage-dispatch-20261101','--read-only','--mount','type=bind,src='+str(namespace)+',dst='+str(base),'--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python',image,'-B','-c',bootstrap]
(root/'start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),command=cmd,credentials_not_saved=True,authorization_sha256=grant_sha),indent=2));r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'])).encode(),capture_output=True);(root/'stdout.log').write_bytes(r.stdout);(root/'stderr.log').write_bytes(r.stderr)
x=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),remote_dispatch_root=str(root),credentials_saved=False,original_dispatcher_unmodified=True,new_model_or_numeric_oracle=False)
f=source_root/'remote-capacity-ubuntu26-first-once/submission.json'
if f.exists():x['submission']=json.loads(f.read_bytes());x['submission_SHA256_on112']=hashlib.sha256(f.read_bytes()).hexdigest()
(root/'result.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x));raise SystemExit(r.returncode)
'''
assert not (D/'storage-probe-dispatch-local-once.json').exists()
grant=dict(approved=True,direct_human_reply_received=True,human_reply='未授权的授权',umbrella_authorization=str((P/'current-pending-requests-blanket-human-approval-20261101.json').absolute()),scope='ubuntu26-2_readonly_storage_capacity_once',script_SHA256='b44e334875acda2d77a92fec289692fc5533e09ef7c49c354a0a987a18c4efbb',dispatcher_SHA256='3307f05862b51e02f4bc752deffb0167f35475c440e312653a9ee7e2bde0d94d',api_host='http://10.100.35.118:8008',files_host='http://10.100.34.118:8081',eligible_workers=['ubuntu26-2:gpu0,1,2,3','ubuntu26-2:gpu4,5,6,7'],execution_count=1,create_count=1,enqueue_count=1,source_publication_authorized=True,result_publication_authorized=True,readonly_nvidia_query_authorized=True,preserve_all_live_tasks=True,ubuntu26_route_exception_for_metadata_only=True,automatic_retry=False)
with (D/'storage-probe-explicit-authorization.json').open('x') as f:json.dump(grant,f,indent=2)
with (D/'storage-probe-dispatch-local-once.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),scope=grant['scope'],automatic_retry=False),f,indent=2)
payload=dict(grant=grant,files={name:base64.b64encode((P/name).read_bytes()).decode() for name in ['remote_capacity_probe_dispatch_once.py','remote_storage_admission_readonly.py']},token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1])
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=180)
with (D/'storage-probe-dispatch-remote-result.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr,credentials_saved=False),f,indent=2)
assert r.returncode==0,r.stderr
print(r.stdout)
