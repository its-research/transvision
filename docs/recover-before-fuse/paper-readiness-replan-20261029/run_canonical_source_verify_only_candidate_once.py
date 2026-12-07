"""One separately authorized canonical-source rank read on112. Mac transports only.

No default execution. Real launch requires the concrete new per-rank source grant,
its remote SHA, original registrations, and the worker's unchanged idle admission.
"""
from pathlib import Path
import argparse
import datetime
import json
import shlex
import subprocess

P=Path(__file__).absolute().parent
TASK='da292c8e4a084b689f8b1daedbc42cbd'
WORKER_SHA='902c16dfba39c16e3e056847bbc9fdbf245a81a808808b817693d5ea350677d5'
REMOTE_SHA=r'''
import sys,json,hashlib
p=json.load(sys.stdin)
print(json.dumps({name:hashlib.sha256(value.encode()).hexdigest() for name,value in p.items()}))
'''
REMOTE_EXEC=r'''
from pathlib import Path
import sys,json,hashlib,tempfile,importlib.util
p=json.load(sys.stdin);raw=p['worker'].encode()
assert hashlib.sha256(raw).hexdigest()=='902c16dfba39c16e3e056847bbc9fdbf245a81a808808b817693d5ea350677d5'
with tempfile.TemporaryDirectory(prefix='rbf-canonical-worker-source-') as temp:
 f=Path(temp)/'worker.py';f.write_bytes(raw)
 spec=importlib.util.spec_from_file_location('canonical_worker',f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 print(json.dumps(m.execute(p['job'])))
'''
VERIFY_RECEIPT=r'''
import sys,json,hashlib
p=json.load(sys.stdin);raw=p['receipt_text'].encode()
assert len(raw)==p['bytes'] and hashlib.sha256(raw).hexdigest()==p['sha256']
print(json.dumps({'saved_receipt_SHA_verified_on112':True,'bytes':len(raw),'sha256':p['sha256']}))
'''


def call(code,payload,timeout=90):
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        '-o','Compression=no','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],
        input=json.dumps(payload),text=True,capture_output=True,timeout=timeout)
    assert r.returncode==0,'Remote operation failed; preserve attempt, no automatic retry'
    return json.loads(r.stdout)


def save(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def registration(task,row):
    task.reload();a=task.artifacts[row['registered_artifact']['artifact']]
    assert str(task.status)=='completed'
    assert a.size==row['registered_artifact']['bytes'] and a.hash==row['registered_artifact']['sha256']
    return dict(source_task=TASK,status=str(task.status),artifact=row['registered_artifact']['artifact'],
        bytes=a.size,sha256=a.hash,url=a.url,observed_at=datetime.datetime.now().astimezone().isoformat())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--rank',type=int,choices=[1,3,4,5,7],required=True)
    ap.add_argument('--authorization',type=Path,required=True)
    ap.add_argument('--authorization-sha256',required=True)
    ap.add_argument('--execute-new-canonical-source-read-on112-once',action='store_true',required=True)
    args=ap.parse_args()
    plan=json.loads(json.loads((P/'teacher1337-canonical-source-corrected17-plan-on112-20261101.json').read_text())['stdout'])
    row=next(x for x in plan['rows'] if x['rank']==args.rank)
    text=args.authorization.read_text();grant=json.loads(text)
    assert grant['approved'] is True and grant['direct_human_reply_received'] is True
    assert grant['scope']=='teacher1337_future17_canonical_source_verify_only_once_per_rank'
    assert grant['rows']==plan['rows'] and grant['worker_SHA256']==WORKER_SHA
    assert grant['execution_count_per_rank']==1 and grant['automatic_retry'] is False
    worker=(P/'canonical_source_verify_only_worker_candidate.py').read_text()
    pins=call(REMOTE_SHA,{'authorization':text,'worker':worker,'controller':Path(__file__).read_text()})
    assert pins['authorization']==args.authorization_sha256 and pins['worker']==WORKER_SHA
    assert pins['controller']==grant['controller_SHA256']
    from clearml import Task
    from clearml.backend_api.session import Session
    task=Task.get_task(task_id=TASK)
    before=registration(task,row)
    headers=Session().add_auth_headers({})
    assert {k.lower() for k in headers}=={'authorization'}
    R=P.parent/'teacher1337-bounded-sequence-stage-20261027'
    names=['original_source_member_wire','stream_original_archive_selected_sequence_wire',
           'original_source_batch_member_wire','stream_original_archive_selected_batch_wire']
    sources={name:(R/(name+'.py')).read_text() for name in names}
    sources['canonical_source_verify_only_wire']=(P/'canonical_source_verify_only_wire.py').read_text()
    job=dict(source_task=TASK,row=row,root='/home/lbin/rbf-teacher1337-canonical-source-verify-only-rank%d-first-20261101'%args.rank,
       sources=sources,inventory_text=Path(row['inventory_path']).read_text(),registration_before=before,
       url=before['url'],headers_in_memory=headers,authorization_text=text,
       authorization_SHA256=args.authorization_sha256,all_rows=plan['rows'])
    out=P/('canonical-source-rank%d-first-once-20261101'%args.rank)
    assert not any(q.is_symlink() for q in (out,*out.parents))
    out.mkdir()  # Retained if admission/SSH fails: never infer permission to retry.
    save(out/'attempt-consumed.json',dict(at=datetime.datetime.now().astimezone().isoformat(),rank=args.rank,
        authorization_SHA256=args.authorization_sha256,code_SHA_on112=pins,automatic_retry=False))
    try:
        observed=call(REMOTE_EXEC,dict(worker=worker,job=job),timeout=None)
        save(out/'remote-stream-receipt-envelope.json',observed)
        after=registration(task,row)
        assert all(after[k]==before[k] for k in ['source_task','status','artifact','bytes','sha256','url'])
        # Exact remote receipt serialization was produced with indent=2 + final LF.
        raw=json.dumps(observed['result'],indent=2)+'\n'
        with (out/'stream-complete.json').open('x') as f:f.write(raw)
        seal=call(VERIFY_RECEIPT,dict(receipt_text=(out/'stream-complete.json').read_text(),
            bytes=observed['receipt_bytes'],sha256=observed['receipt_SHA256']))
        save(out/'complete-source-only.json',dict(source_task=TASK,rank=args.rank,
           before=before,after=after,registered_artifact_before_after_unchanged=True,
           saved_receipt_remote_SHA=seal,all_original_archive_and_member_SHA_verified=True,
           Mac_payload_currentness_verified=False,numeric_acceptance=False,full_scoped_acceptance=False,
           final_source_protocol_join_still_required=True,automatic_retry=False))
    except BaseException as exc:
        save(out/'failure-preserved.json',dict(error_type=type(exc).__name__,automatic_retry=False,
             no_existing_task_modified=True,source_attempt_may_have_started=True))
        raise SystemExit('Source attempt unresolved/failed; preserved; inspect same attempt, never auto-retry') from None


if __name__=='__main__':main()
