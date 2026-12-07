"""Real source metadata positive/negative controls; no payload or numeric reread."""
from pathlib import Path
import base64,datetime,json,shlex,subprocess
from clearml import Task
HERE=Path(__file__).absolute().parent
P=HERE.parent
REMOTE=r'''
from pathlib import Path
import base64,copy,hashlib,importlib.util,json,sys
p=json.load(sys.stdin);sys.dont_write_bytecode=True
root=Path('/home/lbin/rbf0050-canonical-source-join-db-binding-fix-preparation-20261102')
path=root/'join0050_canonical_source_receipt.py'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='bbbeb4bc61b72f17f651ef702ec2ccd1b0510bcd201922ced8bd2afdb42ef5fd'
spec=importlib.util.spec_from_file_location('source0050_protocol_only',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
grant=base64.b64decode(p['grant'],validate=True)
assert hashlib.sha256(grant).hexdigest()==m.GRANT
receipt=(m.SOURCE/'stream-complete.json').read_bytes()
assert hashlib.sha256(receipt).hexdigest()==m.SOURCE_RECEIPT
contract=(m.ROOT/'first0050-complete-cache-candidate-contract.json').read_bytes()
assert hashlib.sha256(contract).hexdigest()==m.CONTRACT
args=[json.loads(receipt),json.loads(base64.b64decode(p['completion'],validate=True)),json.loads(grant),json.loads(contract),p['registration']]
positive=m.source_gates(*args)
mutations=[(1,['after','sha256'],'0'*64),(4,['bytes'],0),(0,['proof','independently_received_members','rank-1/0050/sequence-0.sqlite','sha256'],'0'*64),(0,['proof','original_frozen_producer_proof','all_original_file_members_SHA_passed'],41),(0,['proof','original_frozen_producer_proof','all_original_directory_members_checked'],6),(0,['source_task'],'wrong'),(2,['execution_count_per_rank'],2),(0,['numeric_execution'],True),(2,['payload_storage_allowed'],True),(1,['Mac_payload_currentness_verified'],True),(1,['saved_receipt_remote_SHA','sha256'],'0'*64),(3,['archive_bytes'],0),(4,['status'],'failed'),(0,['proof','canonical_registered_source_selected_stream_SHA_passed'],False),(0,['proof','source_archive_materialized'],True),(0,['proof','original_frozen_producer_proof','source_deleted'],True)]
controls=[]
for i,keys,value in mutations:
 bad=copy.deepcopy(args);target=bad[i]
 for key in keys[:-1]:target=target[key]
 target[keys[-1]]=value
 try:m.source_gates(*bad)
 except (AssertionError,KeyError,ValueError):controls.append('.'.join(keys))
 else:raise AssertionError('tamper accepted:'+str(keys))
for mode in ['missing_member','duplicate_producer_member','duplicate_contract_member','wrong_sequence_members']:
 bad=copy.deepcopy(args)
 if mode=='missing_member':bad[0]['proof']['independently_received_members'].pop('rank-1/0050/timings.json')
 elif mode=='duplicate_producer_member':bad[0]['proof']['original_frozen_producer_proof']['selected_members'][-1]=bad[0]['proof']['original_frozen_producer_proof']['selected_members'][0]
 elif mode=='duplicate_contract_member':bad[3]['original_files'][-1]=bad[3]['original_files'][0]
 else:
  for row in bad[3]['original_files']:row['archive_member']=row['archive_member'].replace('/0050/','/0035/')
 try:m.source_gates(*bad)
 except (AssertionError,KeyError,ValueError):controls.append(mode)
 else:raise AssertionError('tamper accepted:'+mode)
result=dict(source_SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),positive_real_source_protocol=positive,
 negative_controls=controls,numeric_or_model_executed=False,source_payload_reread=False,
 terminal_numeric_report_join_executed=False,cohort_index_advanced=False)
with (root/'source-protocol-controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    task=Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd');task.reload();a=task.artifacts['replay-rank1']
    payload=dict(grant=base64.b64encode((P/'blanket-approved-remote-dispatch-20261101/future17-source-per-rank-explicit-authorization.json').read_bytes()).decode(),
        completion=base64.b64encode((P/'canonical-source-rank1-first-once-20261101/complete-source-only.json').read_bytes()).decode(),
        registration=dict(source_task=task.id,status=str(task.status),artifact='replay-rank1',bytes=a.size,sha256=a.hash,url=a.url,observed_at=datetime.datetime.now().astimezone().isoformat()))
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
    with (HERE/'source-protocol-complete-metadata-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (HERE/'source-protocol-complete-metadata-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
