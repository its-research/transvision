"""Prepare/test canonical source metadata gates only; no event/source payload reread."""
from pathlib import Path
import base64,json,subprocess,shlex,datetime
from clearml import Task
P=Path(__file__).absolute().parent
REMOTE=r'''
import ast,base64,copy,datetime,hashlib,json,sys
from pathlib import Path
p=json.load(sys.stdin);root=Path('/home/lbin/rbf0035-canonical-source-gate-preparation-20261102');root.mkdir(exist_ok=False)
raw=base64.b64decode(p['original'],validate=True)
assert hashlib.sha256(raw).hexdigest()=='34f61669fd02fc891d24ef03dd67985bc7a87e117e494927f46119abe995eec0'
tree=ast.parse(raw);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='source_gates');fn=ast.get_source_segment(raw.decode(),node)
changes=[("r['rank'] == 3","r['rank'] == 1"),("'replay-rank3'","'replay-rank1'"),("completion['rank'] == 3","completion['rank'] == 1"),("['0004', '0025', '0072']","['0022', '0035', '0050', '0068', '0082']"),("len(expected) == 21","len(expected) == 35"),("== 21 and actual","== 35 and actual"),("'rank-3/0025/'","'rank-1/0035/'"),("749ea0db5e61af16f8f8e2b0c1402f18d1ab7498f2a69a60cd4aa20cd096cc87","b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118"),("rank=3, sequence='0025'","rank=1, sequence='0035'"),("selected_members=21","selected_members=35")]
for a,b in changes:
 assert fn.count(a)==1,(a,fn.count(a));fn=fn.replace(a,b)
restored=fn
for a,b in reversed(changes):restored=restored.replace(b,a)
assert ast.dump(ast.parse(restored),include_attributes=False)==ast.dump(ast.parse(ast.get_source_segment(raw.decode(),node)),include_attributes=False)
source="from pathlib import Path\nimport datetime\nTASK='da292c8e4a084b689f8b1daedbc42cbd'\nSOURCE_RECEIPT='122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf'\n"+fn+'\n'
path=root/'source0035_gates.py';path.write_text(source);ns={};exec(compile(source,str(path),'exec'),ns)
grant_raw=base64.b64decode(p['grant'],validate=True);assert hashlib.sha256(grant_raw).hexdigest()=='0b91f4723b38e090c0ca1250f38dd3110127ae3280486cb4633da8902d8d4d46'
receipt_path=Path('/home/lbin/rbf-teacher1337-canonical-source-verify-only-rank1-first-20261101/stream-complete.json');receipt_raw=receipt_path.read_bytes();assert hashlib.sha256(receipt_raw).hexdigest()==ns['SOURCE_RECEIPT']
contract_raw=Path('/home/lbin/rbf-original1337-first0035-cache-numeric-20261031/first0035-complete-cache-candidate-contract.json').read_bytes();assert hashlib.sha256(contract_raw).hexdigest()=='68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d'
args=[json.loads(receipt_raw),json.loads(base64.b64decode(p['completion'],validate=True)),json.loads(grant_raw),json.loads(contract_raw),p['registration']]
positive=ns['source_gates'](*args)
mutations=[(1,['after','sha256'],'0'*64),(4,['bytes'],0),(0,['proof','independently_received_members','rank-1/0035/sequence-0.sqlite','sha256'],'0'*64),(0,['proof','original_frozen_producer_proof','all_original_file_members_SHA_passed'],41),(0,['proof','original_frozen_producer_proof','all_original_directory_members_checked'],6),(0,['source_task'],'wrong'),(2,['execution_count_per_rank'],2),(0,['numeric_execution'],True),(2,['payload_storage_allowed'],True),(1,['Mac_payload_currentness_verified'],True),(1,['saved_receipt_remote_SHA','sha256'],'0'*64),(3,['archive_bytes'],0),(4,['status'],'failed'),(0,['proof','canonical_registered_source_selected_stream_SHA_passed'],False),(0,['proof','source_archive_materialized'],True),(0,['proof','original_frozen_producer_proof','source_deleted'],True)]
controls=[]
for i,keys,v in mutations:
 bad=copy.deepcopy(args);target=bad[i]
 for k in keys[:-1]:target=target[k]
 target[keys[-1]]=v
 try:ns['source_gates'](*bad)
 except (AssertionError,KeyError,ValueError):controls.append('.'.join(keys))
 else:raise AssertionError('tamper accepted:'+str(keys))
for mode in ['missing_member','duplicate_producer_member','duplicate_contract_member']:
 bad=copy.deepcopy(args)
 if mode=='missing_member':bad[0]['proof']['independently_received_members'].pop('rank-1/0035/timings.json')
 elif mode=='duplicate_producer_member':bad[0]['proof']['original_frozen_producer_proof']['selected_members'][-1]=bad[0]['proof']['original_frozen_producer_proof']['selected_members'][0]
 else:bad[3]['original_files'][-1]=bad[3]['original_files'][0]
 try:ns['source_gates'](*bad)
 except (AssertionError,KeyError,ValueError):controls.append(mode)
 else:raise AssertionError('tamper accepted:'+mode)
result=dict(at=datetime.datetime.now().astimezone().isoformat(),source_SHA256=hashlib.sha256(source.encode()).hexdigest(),positive_real_source_protocol=positive,negative_controls=controls,original_source_protocol_other_statements_AST_identical=True,source_payload_reread=False,numeric_or_model_executed=False,terminal_numeric_report_join_executed=False,cohort_index_advanced=False,Mac_computation=False)
(root/'source-protocol-controls.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(proof=result,source_base64=base64.b64encode(source.encode()).decode())))
'''
def main():
 t=Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd');t.reload();a=t.artifacts['replay-rank1']
 payload=dict(original=base64.b64encode((P/'join0025_canonical_source_receipt_remote.py').read_bytes()).decode(),grant=base64.b64encode((P/'blanket-approved-remote-dispatch-20261101/future17-source-per-rank-explicit-authorization.json').read_bytes()).decode(),completion=base64.b64encode((P/'canonical-source-rank1-first-once-20261101/complete-source-only.json').read_bytes()).decode(),registration=dict(source_task=t.id,status=str(t.status),artifact='replay-rank1',bytes=a.size,sha256=a.hash,url=a.url,observed_at=datetime.datetime.now().astimezone().isoformat()))
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
 out=P/'0035-first-single-pass-preparation-20261102'
 with (out/'canonical-source-gate-preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,stdout=r.stdout),f,indent=2)
 assert r.returncode==0,r.stderr
 v=json.loads(r.stdout)
 with (out/'source0035_gates.py').open('xb') as f:f.write(base64.b64decode(v['source_base64'],validate=True))
 with (out/'canonical-source-protocol-controls-on112.json').open('x') as f:json.dump(v['proof'],f,indent=2)
 print(json.dumps(v['proof']))
if __name__=='__main__':main()
