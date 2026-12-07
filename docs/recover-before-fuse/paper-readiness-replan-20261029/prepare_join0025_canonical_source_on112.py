"""Metadata transport only on Mac; all protocol controls execute on112."""
from pathlib import Path
import base64
import datetime
import json
import shlex
import subprocess
from clearml import Task

P = Path(__file__).absolute().parent
D = P / 'blanket-approved-remote-dispatch-20261101'
REMOTE = r'''
from pathlib import Path
import json,sys,base64,hashlib,importlib.util,copy,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf0025-final-canonical-join-candidate-20261102');root.mkdir(exist_ok=False)
raw=base64.b64decode(p['code'],validate=True);path=root/'join0025_canonical_source_receipt_remote.py';path.write_bytes(raw)
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location('candidate',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
contract=json.loads((m.ROOT/'first0025-complete-cache-candidate-contract.json').read_bytes());receipt=json.loads((m.SOURCE/'stream-complete.json').read_bytes())
assert hashlib.sha256((m.SOURCE/'stream-complete.json').read_bytes()).hexdigest()==m.SOURCE_RECEIPT
args=[receipt,json.loads(base64.b64decode(p['completion'])),json.loads(base64.b64decode(p['grant'])),contract,p['registration']]
assert hashlib.sha256(base64.b64decode(p['grant'])).hexdigest()==m.GRANT
positive=m.source_gates(*args)
changes=[(1,('after','sha256'),'0'*64),(4,('bytes',),0),(0,('proof','independently_received_members','rank-3/0025/sequence-0.sqlite','sha256'),'0'*64),(0,('proof','original_frozen_producer_proof','all_original_file_members_SHA_passed'),41),(0,('proof','original_frozen_producer_proof','all_original_directory_members_checked'),6),(0,('source_task',),'wrong'),(2,('execution_count_per_rank',),2),(0,('numeric_execution',),True),(2,('payload_storage_allowed',),True),(1,('Mac_payload_currentness_verified',),True),(1,('saved_receipt_remote_SHA','sha256'),'0'*64),(3,('archive_bytes',),0),(4,('status',),'failed'),(0,('proof','canonical_registered_source_selected_stream_SHA_passed'),False),(0,('proof','source_archive_materialized'),True),(0,('proof','original_frozen_producer_proof','source_deleted'),True)]
results=[]
for i,keys,value in changes:
 bad=copy.deepcopy(args);node=bad[i]
 for k in keys[:-1]:node=node[k]
 node[keys[-1]]=value
 try:m.source_gates(*bad)
 except (AssertionError,KeyError,ValueError):results.append(dict(argument=i,field='.'.join(keys),rejected=True))
 else:raise AssertionError('tamper accepted:'+str(keys))
for mode in ['missing_member','duplicate_producer_member','duplicate_contract_member']:
 bad=copy.deepcopy(args)
 if mode=='missing_member':bad[0]['proof']['independently_received_members'].pop('rank-3/0025/timings.json')
 elif mode=='duplicate_producer_member':bad[0]['proof']['original_frozen_producer_proof']['selected_members'][-1]=bad[0]['proof']['original_frozen_producer_proof']['selected_members'][0]
 else:bad[3]['original_files'][-1]=bad[3]['original_files'][0]
 try:m.source_gates(*bad)
 except (AssertionError,KeyError,ValueError):results.append(dict(field=mode,rejected=True))
 else:raise AssertionError('tamper accepted:'+mode)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),positive_real_source_protocol_passed=positive,negative_controls=results,original_numeric_reader_unmodified=True,actual_final_join_not_executed=True,cohort_index_advanced=False,numeric_or_model_executed=False,Mac_computation=False)
with (root/'source-protocol-controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''


def main():
    task = Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd')
    task.reload()
    a = task.artifacts['replay-rank3']
    registration = dict(source_task=task.id, status=str(task.status), artifact='replay-rank3',
                        bytes=a.size, sha256=a.hash, url=a.url,
                        observed_at=datetime.datetime.now().astimezone().isoformat())
    payload = dict(code=base64.b64encode((P/'join0025_canonical_source_receipt_remote.py').read_bytes()).decode(),
                   completion=base64.b64encode((P/'canonical-source-rank3-first-once-20261101/complete-source-only.json').read_bytes()).decode(),
                   grant=base64.b64encode((D/'future17-source-per-rank-explicit-authorization.json').read_bytes()).decode(),
                   registration=registration)
    r = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
                        'python3 -B -c '+shlex.quote(REMOTE)], input=json.dumps(payload),
                       capture_output=True,text=True,timeout=45)
    with (D/'0025-canonical-final-join-preparation-command-20261102.json').open('x') as f:
        json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f)
    assert r.returncode == 0, r.stderr
    with (D/'0025-canonical-source-protocol-controls-on112-20261102.json').open('x') as f:
        f.write(r.stdout+'\n')
    print(r.stdout)


if __name__ == '__main__':
    main()
