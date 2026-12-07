"""Only authorization metadata and small source transport; all SHA and validation on112."""
from pathlib import Path
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent;P=D.parent
V=P/'V2V-unit6-Linux-independent-route-candidate-20261101'
R=P/'0022-single-pass-stage-repair-candidate-20261102'
G=P.parent/'SparseCoop-lossless-loader-candidate-20261029/fork-gc-memory-candidate-20261030/report-source-path-fix-20261101'
files={'approval.json':P/'current-pending-five-human-approval-20261102.json','0010-preparation.json':P/'0010-original7-remote-stream-source-preparation-20261101.json','0010-entry.py':P/'0010-source7-composite-condition-candidate-20261101/stream0010_composite_source_SHA_once.py','0022-old-grant.json':P/'teacher1337-series17-remote-SHA-candidates-20261031/sequence0022/derived-existing-series-authorization.json','0022-entry.py':R/'control_first0022_single_pass_stage_once.py','V2V-preparation.json':V/'historical-transfer-preparation-on112.json','V2V-remote.py':V/'stage_historical_sources_remote.py','gc-prior-grant.json':D/'GC24-release-readback/specific-gc-control-authorization.json','gc-entry.py':G/'dispatch_gc_control_once.py'}
REMOTE=r'''
from pathlib import Path
import json,sys,base64,hashlib,importlib.util,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-pending-five-approval-binding-20261102');root.mkdir(exist_ok=False)
for name,b64 in p.items():(root/name).write_bytes(base64.b64decode(b64,validate=True))
sha=lambda raw:hashlib.sha256(raw).hexdigest()
a=json.loads((root/'approval.json').read_bytes());assert a['approved'] and a['direct_human_reply_received'] and len(a['requests'])==5
parent=sha((root/'approval.json').read_bytes())
def save(name,v):
 v.update(parent_authorization_SHA256=parent,direct_human_reply='未授权的授权',direct_human_reply_received=True,automatic_retry=False)
 raw=(json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode();(root/name).write_bytes(raw);return dict(name=name,sha256=sha(raw),bytes=len(raw),grant=v)
def load(name):
 spec=importlib.util.spec_from_file_location(name.replace('.','_'),root/name);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
out=[]
files=json.loads((root/'0010-preparation.json').read_bytes())['original_files']
g=dict(approved=True,scope='0010_original7_Mac_to112_stream_SHA_once',destination='lbin@10.100.35.112',files=files,execution_count=1,automatic_retry=False,source_data_transfer_authorized=True,no_remote_payload_storage=True,remote_helper_SHA256='93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547',condition_amendment='original_failed_six_checks_plus_completed_factor_repair',original_container_expected_exit_code=1,factor_repair_report_sha256='b55ed48cbc3e25aaeca17f6d8b9256737094097fa46e20f15376340fd8b21c5b',requires_original0010_successful_exit=False,old_source7_once_slot_reused=True,six_oracles_reexecuted=False,direct_human_reply_received=True)
load('0010-entry.py').validate_grant(g,files);out.append(save('0010-amended-source7-authorization.json',g))
g=json.loads((root/'0022-old-grant.json').read_bytes());g.update(controller_SHA=sha((root/'0022-entry.py').read_bytes()),stage_repair_count=1,original_failed_stage_preserved=True,original_source_preflight_and_numeric_slots_not_added=True,actual_human_message='未授权的授权',authorization_type='existing_series_numeric_plus_new_explicit_stage_repair')
assert g['controller_SHA']=='7844d6133f99727f9673d51a0cf9445430f427d8be879d73cdf483b0e794d304';load('0022-entry.py').validate_authorization(g,'stage',g['stage_manifest_SHA'],g['controller_SHA']);out.append(save('0022-stage-repair-authorization.json',g))
v=json.loads((root/'V2V-preparation.json').read_bytes());m=v['manifest'];assert sum(x['bytes'] for x in m['files'])+m['archive']['bytes']==309409798
assert sha(json.dumps(m,sort_keys=True,separators=(',',':')).encode())==v['manifest_sha256'];assert sha((root/'V2V-remote.py').read_bytes())=='af085ada3bce22e88a8e5b31195bb34aae5409c59f993df439fe55394797cca0'
g=dict(request_id=m['request_id'],approved=True,max_attempts=1,manifest_sha256=v['manifest_sha256'],remote_entry_sha256='af085ada3bce22e88a8e5b31195bb34aae5409c59f993df439fe55394797cca0',archive_reader_sha256='8d385e60770b2897952d31c63d9eb03c83f806e775b1dff21b768e1556057125',total_transport_bytes=309409798,numeric_or_model_execution_authorized_by_this_grant=False)
out.append(save('V2V-historical-stage-authorization.json',g))
g=json.loads((root/'gc-prior-grant.json').read_bytes());assert g['package_sha256']=='69b05c48b540b86c5dde0dff9fd42a8484cace62ee98be355e7f0ff7f0a20303'
assert sha((root/'gc-entry.py').read_bytes())=='b1d9709b7780eeafb1829cb6ca23ebfc5934f8754af75231dd19062a9ff8de56';g.update(human_approved=True,report_path_repair_retry_count=1,bootstrap_SHA256='eaa8a9436a753b9ed94a4b6d62a30fdfe3b5adc6ac3b500776da2992c29504df',original_failed_task_preserved='8dd3bf0dcf064ac8b9e77606f80fd542',new_model_retry_authorized=False)
out.append(save('GC24-report-path-repair-authorization.json',g))
result=dict(at=datetime.datetime.now().astimezone().isoformat(),parent_authorization_SHA256=parent,bindings=out,numeric_or_model_or_transfer_attempt_started=False,all_SHA_and_grant_checks_on112=True,Mac_computation=False)
(root/'bindings.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps({k:base64.b64encode(v.read_bytes()).decode() for k,v in files.items()}),capture_output=True,text=True)
with (D/'pending-five-approval-bindings-execution-20261102.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,ensure_ascii=False,indent=2)
assert r.returncode==0,r.stderr
value=json.loads(r.stdout)
for item in value['bindings']:
 with (D/item['name']).open('x') as f:json.dump(item['grant'],f,ensure_ascii=False,indent=2);f.write('\n')
# Save exact returned bytes representation to retain remote SHA for future entry calls.
for item in value['bindings']:(D/item['name']).write_text(json.dumps(item['grant'],ensure_ascii=False,indent=2)+'\n')
with (D/'pending-five-approval-bindings-on112-20261102.json').open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
print(json.dumps({k:v for k,v in value.items() if k!='bindings'},ensure_ascii=False));print(json.dumps([{'name':x['name'],'sha256':x['sha256']} for x in value['bindings']]))
