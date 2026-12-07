"""Small frozen control-source staging. No Task created and no replay run."""
from pathlib import Path
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent;U=P/'V2V-unit6-held-original-complete-preparation-20261030'
remote=r'''
import sys,json,base64,pathlib,hashlib,importlib.util,datetime
p=json.load(sys.stdin);B=pathlib.Path('/Volumes/Data/test/recover-before-fuse')
root=pathlib.Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');assert not root.exists();root.mkdir()
ns=root/'namespace';rel=pathlib.Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-held-original-complete-preparation-20261030');out=ns/rel;out.mkdir(parents=True)
for n,b in p['files'].items():
 assert pathlib.Path(n).name==n;(out/n).write_bytes(base64.b64decode(b,validate=True))
identity=(out/'unit6-release-identity.json').read_bytes()
assert hashlib.sha256(identity).hexdigest()=='0b355a1d3a07257a68423e81a998a02a589022f371b0ae9471e9d13125636d08'
for n,h in json.loads(identity)['files'].items():assert hashlib.sha256((out/n).read_bytes()).hexdigest()==h
spec=importlib.util.spec_from_file_location('unit6_frozen_release_gate',out/'unit6_release_gate.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
contract=m.sources();grant=p['grant'];m.validate_authority(grant)
g=(json.dumps(grant,indent=2)+'\n').encode();(out/'specific-unit6-first-once-authorization.json').write_bytes(g)
assert m.authority()==grant
pre=base64.b64decode(p['predecessor'],validate=True);assert hashlib.sha256(pre).hexdigest()=='51e7e94db7b6d21af0503706d8213472efb4940e3f04c8969d0b5407a3c4d097'
q=ns/'V2V-first-five-complete-case-readback-20261027T2158/five-complete-cases-terminal-readback.json';q.parent.mkdir(parents=True);q.write_bytes(pre)
r=json.loads(pre);assert r['observed_pipeline_exit_code']==0 and r['counts']['cases']==5 and not r['full81_accepted']
result=dict(at=datetime.datetime.now().astimezone().isoformat(),remote_root=str(root),unit6_control_namespace=str(out),authorization_SHA256=hashlib.sha256(g).hexdigest(),original_source_gate_and_specific_authority_passed=True,original_five_unit_predecessor_SHA_and_completion_passed=True,unit_index=6,events=contract['events'],factor_rows=contract['factor_rows'],Task_created=False,source_published_to_API=False,resource_probe_or_production_attempts_consumed=0,numeric_or_model_started=False,remaining=['Wait for SparseCoop terminal and fresh physical idle ubuntu26 gate','Execute original once resource probe and fullSHA collection','Run production only if all original resource/input/container gates pass','Complete registered outputs SHA and six original independent checks'],original_failure_and_input_budgets_unchanged=True,teacher_modified=False,Mac_computation=False)
b=(json.dumps(result,indent=2)+'\n').encode();(root/'preparation-proof.json').write_bytes(b)
print(json.dumps(dict(data=base64.b64encode(b).decode(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())))
'''
grant=dict(human_approved=True,question_item_id='direct-human-message:未授权的授权:V2V_unit6_held_complete_preparation',actual_human_answer='未授权的授权',umbrella_authorization=str(P/'current-pending-requests-blanket-human-approval-20261101.json'),release_identity_sha256='0b355a1d3a07257a68423e81a998a02a589022f371b0ae9471e9d13125636d08',kind='direct_specific_unit6_first_publication_and_execution_once_v1',api_destination='http://10.100.35.118:8008',artifact_destination='http://10.100.34.118:8081',unit_index=6,events=304,factor_rows=38754,bootstrap_sha256='43ea0c8f7c116420f98e7d146df0ea8d24ca72f7123de19e3b2930856911717e',resource_probe_sha256='2f4c9c52b6431386c5b3239de849b54d7a58aef3ba9ed88d1f707510fa4c1342',maximum_probe_attempts=1,maximum_production_attempts=1,maximum_independent_pipeline_attempts=1,complete_six_checks_authorized=True,automatic_retry=False,unit5_retry_authorized=False,full81_acceptance_predeclared=False,teacher_modification_authorized=False)
with (U/'specific-unit6-first-once-authorization.json').open('x') as f:json.dump(grant,f,indent=2);f.write('\n')
identity=json.loads((U/'unit6-release-identity.json').read_bytes());names=list(identity['files'])+['unit6-release-identity.json'];payload=dict(grant=grant,files={n:base64.b64encode((U/n).read_bytes()).decode() for n in names},predecessor=base64.b64encode(Path('/Volumes/Data/test/recover-before-fuse/V2V-first-five-complete-case-readback-20261027T2158/five-complete-cases-terminal-readback.json').read_bytes()).decode())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=60)
with (D/'unit6-control-stage-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Task_created=False),f,indent=2)
assert r.returncode==0,r.stderr
d=json.loads(r.stdout)
with (D/'unit6-control-namespace-and-authority-preflight-on112.json').open('xb') as f:f.write(base64.b64decode(d['data'],validate=True))
print(json.dumps({k:v for k,v in d.items() if k!='data'}))
