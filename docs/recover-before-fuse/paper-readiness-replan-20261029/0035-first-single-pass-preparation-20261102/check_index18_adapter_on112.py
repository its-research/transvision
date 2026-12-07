"""Synthetic final proof/report guard tests. Never writes a qualified index."""
from pathlib import Path
import ast,json,hashlib,copy,platform,sys,datetime,types
root=Path(__file__).absolute().parent;payload=json.load(sys.stdin);fixture=root/'index-fixture';fixture.mkdir();P=fixture/'project';P.mkdir();OUT=fixture/'index-output';OUT.mkdir();PROOF=fixture/'source-join.json';REPORT=fixture/'report.json'
import base64
writer=P/'0035-first-single-pass-preparation-20261102/join0035_canonical_source_receipt_remote.py';writer.parent.mkdir();writer.write_bytes(base64.b64decode(payload['writer'],validate=True));assert hashlib.sha256(writer.read_bytes()).hexdigest()=='a44efdd82407c4ec3265e548f52142b2979f2aa5cd29376b4401d3eb810eaee1'
original=P/'join_collected_teacher1337_receipt.py';original.write_bytes(base64.b64decode(payload['original_join'],validate=True));assert hashlib.sha256(original.read_bytes()).hexdigest()=='1c383068fb8e9f4ff9241c58e72f7ade2b9b14d8461f40b9c18de10156429dd3'
source=root/'checked_prior_and_canonical0035_index_adapter.py';b=source.read_bytes();assert hashlib.sha256(b).hexdigest()=='6f6fb67849e8ebda76d1516c359ad1d69876db1f175ca59b24a6866956ea0460';tree=ast.parse(b)
ns=dict(Path=Path,P=P,OUT=OUT,PROOF=PROOF,REPORT=REPORT,platform=platform,sys=sys,hashlib=hashlib,json=json,copy=copy,ast=ast)
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['sha','validate_canonical_index_receipt','adapted_join']];exec(compile(ast.Module(body=functions,type_ignores=[]),'actual-index-adapter-guards','exec'),ns)
def save(q,v):q.write_text(json.dumps(v,indent=2)+'\n')
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
factor=dict(rows=2119,atol=1e-4,rtol=1e-4,max_abs_error=1e-6)
report=dict(unchanged_six_oracles_complete=True,sequence_id='0035',seed=1337,original_database_sha256='b96f8e56f9404153340fcc5f86098adc251ab614f2f56526f5d7ff7a62e4e118',compact_database_sha256='b1e003296f354696689a32f614f3035e8bb5aaa958744cb445bd546f903a7526',numeric=dict(targets=dict(labels=123)))
save(REPORT,report)
proof=dict(kind='original0035_explicit_canonical_source_six_numeric_factor_join_v1',sequence='0035',seed=1337,source_task='da292c8e4a084b689f8b1daedbc42cbd',events=117,factor_rows=2119,labels=123,contract_SHA256='68b862adce40a627c0b0b0d7d8a2811e2cf41c8e8f4b6f2754898d78ce838a1d',source_receipt_SHA256='122e70f2a3dba5b5aac0fbb0ffb0cd240745f3bce17a29f23222dd28e6d170bf',original_numeric_report_check=dict(original_numeric_report_conditions_passed=True),original_terminal_identity=dict(Status='exited',Running=False,ExitCode=0,StartedAt='2026-11-01T20:49:04.37120412Z'),sequence_source_numeric_factor_join_passed=True,original_numeric_reader_unmodified=True,original_batch_source_reader_unmodified=True,numeric_or_model_reexecuted=False,Mac_payload_currentness_verified=False,original_reports_and_source_headers_rewritten=False,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],target_report_SHA256=sha(REPORT),original_factor_report=factor)
save(PROOF,proof);ns['PROOF_SHA']=sha(PROOF)
receipt=dict(kind='canonical0035_index_consumer_receipt_v1',sequence='0035',seed=1337,events=117,observations=2119,factor_rows=2119,teacher_model_improvement_labels=123,canonical_source_numeric_factor_join=dict(path=str(PROOF),sha256=ns['PROOF_SHA']),target_report=str(REPORT),target_report_SHA=sha(REPORT),original_factor_report=factor,legacy_headers_rewritten=False,Mac_payload_currentness_verified=False)
receipt_path=OUT/'canonical0035-index-receipt.json';save(receipt_path,receipt);ns['validate_canonical_index_receipt'](receipt_path);checks=['synthetic complete canonical receipt accepted; not current qualification']
for key,val in [('kind','wrong'),('sequence','0025'),('seed',3407),('events',116),('factor_rows',0),('teacher_model_improvement_labels',0),('target_report_SHA','0'*64),('legacy_headers_rewritten',True),('Mac_payload_currentness_verified',True)]:
 bad=copy.deepcopy(receipt);bad[key]=val;save(receipt_path,bad)
 try:ns['validate_canonical_index_receipt'](receipt_path)
 except (AssertionError,KeyError,ValueError):checks.append('receipt rejects '+key)
 else:raise AssertionError('receipt tamper accepted:'+key)
save(receipt_path,receipt)
for key,val in [('source_task','wrong'),('contract_SHA256','0'*64),('source_receipt_SHA256','0'*64),('sequence_source_numeric_factor_join_passed',False),('original_numeric_reader_unmodified',False),('semantic_ATOL_RTOL',[1e-7,1e-7]),('factor_ATOL_RTOL',[1e-3,1e-3]),('labels',True)]:
 bad=copy.deepcopy(proof);bad[key]=val;save(PROOF,bad);ns['PROOF_SHA']=sha(PROOF);r=copy.deepcopy(receipt);r['canonical_source_numeric_factor_join']['sha256']=ns['PROOF_SHA'];save(receipt_path,r)
 try:ns['validate_canonical_index_receipt'](receipt_path)
 except (AssertionError,KeyError,ValueError):checks.append('proof rejects '+key+' after outer SHA rebind')
 else:raise AssertionError('proof tamper accepted:'+key)
for key,val in [('Status','running'),('Running',True),('ExitCode',1),('StartedAt','2026-11-01T00:00:00Z')]:
 bad=copy.deepcopy(proof);bad['original_terminal_identity'][key]=val;save(PROOF,bad);ns['PROOF_SHA']=sha(PROOF);r=copy.deepcopy(receipt);r['canonical_source_numeric_factor_join']['sha256']=ns['PROOF_SHA'];save(receipt_path,r)
 try:ns['validate_canonical_index_receipt'](receipt_path)
 except (AssertionError,KeyError,ValueError):checks.append('terminal identity rejects '+key+' after outer SHA rebind')
 else:raise AssertionError('terminal tamper accepted:'+key)
save(PROOF,proof);ns['PROOF_SHA']=sha(PROOF);save(receipt_path,receipt)
# Use the real pinned prior metadata only for an in-memory arithmetic regression.
prior_path=Path('/home/lbin/rbf0025-checked-prior-evidence-stage-20261102/index-output/original1337-seventeen-targets-seventeen-factors-current-source-join-20261102.json');assert sha(prior_path)=='39162df8ecc3300f230cef679db29f9f73399f264f30b0815fbcbc8c2456e580';prior=json.loads(prior_path.read_bytes());before=copy.deepcopy(prior)
def forbidden(*args):raise AssertionError('legacy audit must not be called for canonical protocol')
audit=types.SimpleNamespace(safe=lambda q:Path(q),load=lambda q:json.loads(Path(q).read_bytes()),sha=sha,audit=forbidden)
o=types.SimpleNamespace(audit=audit,copy=copy,datetime=datetime)
joined=ns['adapted_join'](o)(prior,receipt_path)
assert prior==before;assert joined['full_scoped_qualified_sequences']==18 and joined['full_scoped_qualified_events']==2345 and joined['factor_qualified_rows']==56746
assert joined['full_scoped_qualified_labels']==prior['full_scoped_qualified_labels']+123
for old,new in zip(prior['rows'],joined['rows']):
 if old['sequence']!='0035':assert old==new
assert joined['full46_accepted'] is False and joined['priority_training_admitted'] is False;checks.append('original index arithmetic and old17 rows unchanged in memory; no index written')
try:ns['adapted_join'](o)(joined,receipt_path)
except AssertionError:checks.append('original duplicate qualification rejection retained')
else:raise AssertionError('duplicate count accepted')
assert not (root/'original1337-eighteen-targets-eighteen-factors-current-source-join-20261102.json').exists()
result=dict(controls=checks,count=len(checks),adapter_SHA256=sha(source),synthetic_proof_not_actual_numeric_acceptance=True,actual_prior17_SHA_verified=True,original_checked_prior_execution_not_repeated_in_this_fixture=True,prior_unmodified=True,qualified_index_not_written=True,original_join_AST_reverse_check_passed=True,models_or_oracles_or_database_reads=False)
(root/'adapter-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
