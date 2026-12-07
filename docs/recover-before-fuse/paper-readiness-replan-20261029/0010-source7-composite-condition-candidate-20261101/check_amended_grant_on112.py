"""Exercise amended-source permission predicates, not the source transfer."""
from pathlib import Path
import json,subprocess,shlex,base64
D=Path(__file__).absolute().parent;P=D.parent
remote=r'''
import sys,json,base64,hashlib,copy,types,datetime
p=json.load(sys.stdin);raw=base64.b64decode(p['entry'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='9d08c43329bd108be2782fe3d7c9e9d8eb983937b88139479708b52c6be02ee9'
module=types.ModuleType('amended_source_grant_controls');module.__file__='/tmp/metadata-only-not-real-entry.py';exec(compile(raw,module.__file__,'exec'),module.__dict__)
files=p['files'];good=dict(approved=True,direct_human_reply_received=True,scope='0010_original7_Mac_to112_stream_SHA_once',destination='lbin@10.100.35.112',files=files,execution_count=1,automatic_retry=False,source_data_transfer_authorized=True,no_remote_payload_storage=True,remote_helper_SHA256='93c62b65d1910d70f238580207ffb6419a4fa9341197ea5571cb67847526b547',condition_amendment='original_failed_six_checks_plus_completed_factor_repair',original_container_expected_exit_code=1,factor_repair_report_sha256='b55ed48cbc3e25aaeca17f6d8b9256737094097fa46e20f15376340fd8b21c5b',requires_original0010_successful_exit=False,old_source7_once_slot_reused=True,six_oracles_reexecuted=False,synthetic_not_human_authority=True)
module.validate_grant(good,files);negative=[]
for key,value in [('approved',False),('direct_human_reply_received',False),('destination','other'),('execution_count',2),('execution_count',True),('automatic_retry',True),('no_remote_payload_storage',False),('remote_helper_SHA256','bad'),('condition_amendment','old_success'),('original_container_expected_exit_code',0),('factor_repair_report_sha256','bad'),('requires_original0010_successful_exit',True),('old_source7_once_slot_reused',False),('six_oracles_reexecuted',True)]:
 bad=copy.deepcopy(good);bad[key]=value
 try:module.validate_grant(bad,files)
 except AssertionError:negative.append(key)
 else:raise AssertionError('Invalid grant accepted '+key)
legacy=copy.deepcopy(good)
for key in ['condition_amendment','original_container_expected_exit_code','factor_repair_report_sha256','old_source7_once_slot_reused','six_oracles_reexecuted']:legacy.pop(key)
try:module.validate_grant(legacy,files)
except KeyError:negative.append('legacy_grant_without_amendment')
else:raise AssertionError('Legacy conditional approval silently widened')
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),positive_synthetic_amended_grant_passed=True,negative_rejections=len(negative),negative_cases=negative,old_conditional_grant_not_silently_amended=True,actual_human_amended_reply_received=False,source_files=7,source_total_bytes=sum(r['bytes'] for r in files),actual_original_source_payload_read_or_transferred=False,numeric_or_model_executed=False,Mac_computation=False)))
'''
prep=json.loads((P/'0010-original7-remote-stream-source-preparation-20261101.json').read_bytes())
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(entry=base64.b64encode((D/'stream0010_composite_source_SHA_once.py').read_bytes()).decode(),files=prep['original_files'])),capture_output=True,text=True,timeout=30)
with (D/'amended-grant-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
with (D/'amended-grant-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
