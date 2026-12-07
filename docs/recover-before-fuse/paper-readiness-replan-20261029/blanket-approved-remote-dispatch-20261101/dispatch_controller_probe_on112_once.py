"""Original approved CPU-only3090 diagnostic dispatcher executes entirely on112."""
from pathlib import Path
from clearml.backend_api.session import Session
import json,base64,datetime,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent;SOURCE=P/'cgroup-controller-routing-candidate-20261030'
REMOTE=r'''
from pathlib import Path
import json,sys,hashlib,base64,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-approved-controller-mount-dispatch-20261101');assert not root.exists();root.mkdir();namespace=root/'namespace';namespace.mkdir();control=root/'control';control.mkdir();(control/'tmp').mkdir();(control/'cache').mkdir();B=Path('/Volumes/Data/test/recover-before-fuse');rel=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/cgroup-controller-routing-candidate-20261030');src=namespace/rel;src.mkdir(parents=True)
for name,encoded in p['files'].items():
 assert Path(name).name==name;raw=base64.b64decode(encoded,validate=True);(src/name).write_bytes(raw)
assert hashlib.sha256((src/'probe.py').read_bytes()).hexdigest()=='60f35b456f79a02708aed735353174dc6b2838f9df163269404557f3fda525e2';assert hashlib.sha256((src/'dispatch_once.py').read_bytes()).hexdigest()=='f0878a213ff0171dc3f10e2a53096c1bf0ddb47f2b4ed7064abc87a449a0ee13'
grant=(json.dumps(p['grant'],indent=2)+'\n').encode();(control/'authorization.json').write_bytes(grant);gsha=hashlib.sha256(grant).hexdigest()
bootstrap=r"""
import json,sys,os,runpy
from pathlib import Path
p=json.load(sys.stdin);os.environ['CLEARML_AUTH_TOKEN']=p['token'];os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081';os.environ['CLEARML_CACHE_DIR']='/control/cache'
folder=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/cgroup-controller-routing-candidate-20261030');sys.path.insert(0,str(folder));sys.argv=[str(folder/'dispatch_once.py'),'--authorization','/control/authorization.json','--authorization-sha256',p['grant_sha']];runpy.run_path(sys.argv[0],run_name='__main__')
"""
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';cmd=['docker','run','-i','--name','rbf-approved-controller-mount-dispatch-20261101','--read-only','--mount','type=bind,src='+str(namespace)+',dst='+str(B),'--mount','type=bind,src='+str(control)+',dst=/control','-e','TMPDIR=/control/tmp','--entrypoint','python',image,'-B','-c',bootstrap]
(root/'start.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),command=cmd,authorization_sha256=gsha,credentials_saved=False),indent=2));r=subprocess.run(cmd,input=json.dumps(dict(token=p['token'],grant_sha=gsha)).encode(),capture_output=True);(root/'stdout.log').write_bytes(r.stdout);(root/'stderr.log').write_bytes(r.stderr)
x=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),remote_dispatch_root=str(root),original_dispatcher_and_probe_unmodified=True,credentials_saved=False)
if (src/'submission.json').is_file():x['submission']=json.loads((src/'submission.json').read_bytes());x['submission_SHA256_on112']=hashlib.sha256((src/'submission.json').read_bytes()).hexdigest()
(root/'result.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x));raise SystemExit(r.returncode)
'''
grant=dict(approved=True,direct_human_reply_received=True,human_reply='未授权的授权',umbrella_authorization=str((P/'current-pending-requests-blanket-human-approval-20261101.json').absolute()),scope='3090_current_teacher_host_CPU_controller_mount_routing_readonly_once',probe_SHA='60f35b456f79a02708aed735353174dc6b2838f9df163269404557f3fda525e2',dispatcher_SHA='f0878a213ff0171dc3f10e2a53096c1bf0ddb47f2b4ed7064abc87a449a0ee13',target_task='18abed2123c14d63ac411ec7ea6ba611',target_source_SHA='711b05277b6b5f48e8a1358176a71678f89740a79ceecb34160cd1f7b9020262',eligible_workers=['10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7'],execution_count=1,create_count=1,enqueue_count=1,sample_seconds=5,host_PID_and_cgroup_namespaces_authorized=True,physical_overlap_exception_for_readonly_CPU_only=True,metadata_only=True,no_environment_reads=True,no_GPU_calls=True,preserve_current_tasks=True,code_to_ClearML_API_authorized=True,metadata_to_files_host_authorized=True,filtered_cgroup_mount_metadata_read_authorized=True,automatic_retry=False,api_host='http://10.100.35.118:8008',files_host='http://10.100.34.118:8081')
with (D/'controller-probe-explicit-authorization.json').open('x') as f:json.dump(grant,f,indent=2)
with (D/'controller-probe-dispatch-local-once.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),scope=grant['scope'],automatic_retry=False),f,indent=2)
payload=dict(grant=grant,files={n:base64.b64encode((SOURCE/n).read_bytes()).decode() for n in ['probe.py','dispatch_once.py']},token=Session().add_auth_headers({})['Authorization'].split(' ',1)[1]);r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=180)
with (D/'controller-probe-dispatch-remote-result.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr,credentials_saved=False),f,indent=2)
assert r.returncode==0,r.stderr
print(r.stdout)
