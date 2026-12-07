"""Fail-closed report/source controls; never execute numeric teacher algorithms."""
import ast,copy,hashlib,importlib.util,json
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prefix_controls',P/'verify_prefix_targets.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
passed=[]
def check(name,call,expected):
 accepted=True
 try:call()
 except AssertionError:accepted=False
 assert accepted is expected,name
 passed.append(name)
report={'prefix_parity_passed':True,'events':8,'input_plan':{'expected_events':8,'expected_sequences':['0000']},'predictions_exact':True,'audit_targets_actions_factors_exact':True,'witnesses_fully_decoded_bytes_and_SHA_equal':True,'audit_chain_validated_separately':True,'teacher_target_rows_compared':1,'full_teacher_acceptance':False}
check('valid_scope',lambda:m.verify_report_scope(report),True)
for key,value in [('events',7),('predictions_exact',False),('audit_targets_actions_factors_exact',False),('witnesses_fully_decoded_bytes_and_SHA_equal',False),('teacher_target_rows_compared',0),('full_teacher_acceptance',True)]:
 r=copy.deepcopy(report);r[key]=value
 check('reject_'+key,lambda r=r:m.verify_report_scope(r),False)
r=copy.deepcopy(report);r['input_plan']['expected_sequences']=['0002']
check('reject_other_sequence',lambda:m.verify_report_scope(r),False)
digest='1'*64
r={'database_sha256':digest,'sequence_id':'0000','events':8,'scientific_acceptance':False}
for kind in ['numeric','trajectory']:r[kind]={'database_sha256':digest,'events':8,'atol':1e-8,'rtol':1e-8,'labels':1,'all_18_features_and_signed_targets_independently_recomputed':True}
check('valid_numeric_report_shape',lambda:m.check_result(r,database_sha=digest),True)
for kind,key,value in [('numeric','atol',1e-4),('trajectory','rtol',1e-4),('numeric','labels',0),('trajectory','events',7),('trajectory','database_sha256','2'*64),('numeric','all_18_features_and_signed_targets_independently_recomputed',False),('trajectory','labels',2)]:
 bad=copy.deepcopy(r);bad[kind][key]=value
 check('reject_'+kind+'_'+key,lambda bad=bad:m.check_result(bad,database_sha=digest),False)
source=P/'prefix-oracle/verify_portable_sequence_targets_candidate.py'
tree=ast.parse(source.read_text());pins=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PINS' for t in n.targets)))
for name,d in pins.items():assert m.sha(P/'prefix-oracle/independent-storage-v2'/name)==d,name
# Load the frozen wrapper only, not load_oracles/verify_targets: no numerical execution.
import sys
sys.path.insert(0,str(P/'prefix-oracle'))
spec=importlib.util.spec_from_file_location('frozen_wrapper_control',source);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
assert f.PINS==pins and callable(f.verify_targets)
pins_path=P/'prefix-oracle-source-pins.json'
for name,d in json.loads(pins_path.read_text()).items():assert m.sha(P/name)==d,name
out={'control_script_sha256':m.sha(Path(__file__)),'entry_sha256':m.sha(P/'verify_prefix_targets.py'),'source_pins_sha256':m.sha(pins_path),'passed':passed,'frozen_oracle_pins_match':True,'wrapper_import_passed':True,'actual_target_recomputation_executed':False,'remote_admission_pending':True}
(P/'prefix-entry-controls.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
