"""First0050 terminal source/report join under the existing series grant.

Mac transports existing evidence; all hash and report verification runs on112.
"""
from pathlib import Path
import base64
import datetime
import json
import shlex
import subprocess
from clearml import Task

HERE=Path(__file__).absolute().parent
P=HERE.parent
COLLECTION=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-first0050-terminal-collection-20261102')
GRANT=P/'teacher1337-series-direct-authorization-20261030T130246/direct-human-series-approval.json'
REMOTE=r'''
from pathlib import Path
import base64,datetime,hashlib,importlib.util,json,subprocess,sys
p=json.load(sys.stdin);sys.dont_write_bytecode=True
raw=base64.b64decode(p['series_grant'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='cff87e1d778160b0d48c5163e6513f819822adcaddcd06c2383dcda0dd48f415'
g=json.loads(raw)
assert g['approved'] is True and g['direct_human_message_received'] is True
assert g['actual_human_message']=='该系列任务全部批准'
assert g['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
assert g['new_failure_no_automatic_retry'] is True
slot=next(s for s in g['slots'] if s['sequence']=='0050')
assert slot['max_next_attempt_count']==slot['execution_count']==1
assert slot['events']==169 and slot['factor_rows']==3895
assert g['semantic_ATOL_RTOL']==[1e-8,1e-8] and g['factor_ATOL_RTOL']==[1e-4,1e-4]
root=Path('/home/lbin/rbf0050-canonical-source-join-db-binding-fix-preparation-20261102')
path=root/'join0050_canonical_source_receipt.py'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd'
controls=json.loads((root/'source-protocol-controls.json').read_bytes())
assert controls['source_SHA256']=='bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd'
assert len(controls['negative_controls'])==20
assert controls['numeric_or_model_executed'] is False and controls['source_payload_reread'] is False
state=json.loads(subprocess.check_output(['docker','inspect','226803daf900231070466853afed7bcedb39a85e785b123a237857ade30b75f1'],text=True))[0]
assert state['State']['Status']=='exited' and state['State']['ExitCode']==0
assert state['State']['StartedAt']=='2026-11-02T02:05:14.816563216Z' and state['RestartCount']==0
with (root/'final-join-start.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),automatic_retry=False),f)
try:
 spec=importlib.util.spec_from_file_location('qualified0050_canonical_join',path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 result=m.join(p)
 body=(json.dumps(result,indent=2)+'\n').encode()
 dest=root/'complete-source-numeric-factor-join.json'
 with dest.open('xb') as f:f.write(body)
 print(json.dumps(dict(raw=base64.b64encode(body).decode(),bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),remote_path=str(dest))))
except BaseException as exc:
 with (root/'final-join-failure-preserved.json').open('x') as f:json.dump(dict(error_type=type(exc).__name__,error=str(exc),automatic_retry=False),f)
 raise
'''

def call(code,payload):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -B -c '+shlex.quote(code)],
        input=json.dumps(payload),capture_output=True,text=True)

def main():
    output=P/'0050-canonical-final-join-20261102'
    assert not output.exists()
    inventory=json.loads((COLLECTION/'remote-inventory-and-payload.json').read_bytes())
    saved=json.loads((COLLECTION/'saved-small-files-remote-SHA.json').read_bytes())
    assert saved['saved_small_files_streamed_back_to112_SHA_passed'] is True
    task=Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd');task.reload()
    a=task.artifacts['replay-rank1']
    registration=dict(source_task=task.id,status=str(task.status),artifact='replay-rank1',bytes=a.size,sha256=a.hash,url=a.url,observed_at=datetime.datetime.now().astimezone().isoformat())
    payload=dict(series_grant=base64.b64encode(GRANT.read_bytes()).decode(),
        grant=base64.b64encode((P/'blanket-approved-remote-dispatch-20261101/future17-source-per-rank-explicit-authorization.json').read_bytes()).decode(),
        source_completion=base64.b64encode((P/'canonical-source-rank1-first-once-20261101/complete-source-only.json').read_bytes()).decode(),
        current_registration=registration,original_collector_stage=inventory['remote_collector_source_stage'],
        saved_transport_proof=base64.b64encode((COLLECTION/'saved-small-files-remote-SHA.json').read_bytes()).decode(),
        saved_files={n:base64.b64encode((COLLECTION/'readback'/n).read_bytes()).decode() for n in saved['files']})
    output.mkdir()
    run=call(REMOTE,payload)
    (output/'execution.json').write_text(json.dumps(dict(exit=run.returncode,stderr=run.stderr),indent=2)+'\n')
    assert run.returncode==0,run.stderr
    result=json.loads(run.stdout)
    destination=output/'complete-source-numeric-factor-join.json'
    destination.write_bytes(base64.b64decode(result['raw'],validate=True))
    result['raw']=base64.b64encode(destination.read_bytes()).decode()
    verify="import json,sys,base64,hashlib;p=json.load(sys.stdin);b=base64.b64decode(p['raw'],validate=True);assert len(b)==p['bytes'] and hashlib.sha256(b).hexdigest()==p['sha256'];print(json.dumps(dict(all_saved_bytes_SHA_verified_on112=True,bytes=len(b),sha256=p['sha256'])))"
    checked=call(verify,result);assert checked.returncode==0,checked.stderr
    (output/'complete-saved-SHA-readback.json').write_text(checked.stdout+'\n')
    print(json.dumps(dict(output=str(destination),cohort_index_advanced=False,full46_accepted=False)))

if __name__=='__main__':main()
