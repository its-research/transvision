"""Reader controls against already sealed0087 bytes, no model/oracle execution."""
from pathlib import Path
import base64,json,shlex,subprocess
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import base64,copy,hashlib,importlib.util,json,sys
p=json.load(sys.stdin);sys.dont_write_bytecode=True
root=Path('/home/lbin/rbf-single-pass-report-reader-controls-20261102');root.mkdir(exist_ok=False)
raw=base64.b64decode(p['reader'],validate=True);compile(raw,'single_pass_report_contract.py','exec')
path=root/'single_pass_report_contract.py';path.write_bytes(raw)
spec=importlib.util.spec_from_file_location('new_single_pass_protocol_reader',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
original=Path('/home/lbin/rbf-teacher-single-numeric-pass-source-candidate-20261102/output/once')
report_path=original/'candidate-report.json';body=report_path.read_bytes()
assert hashlib.sha256(body).hexdigest()=='6aac033f1e9055a91588b3585a48c99193e88aaa506acb03fa06bd16063322ac'
report=json.loads(body);requests=(original/'candidate-requests.bin').read_bytes();results=(original/'candidate-results.bin').read_bytes()
expected=dict(events=20,labels=17307,database_sha256='6fa8f386718155f26b7f5e1605633bd9f62cd7cd851285bbdc90830921ec04f9')
positive=m.validate_files(report_path,hashlib.sha256(body).hexdigest(),original/'candidate-requests.bin',original/'candidate-results.bin',expected)
assert positive['sequence_scientific_acceptance'] is False
tests=[
 (['phase'],'baseline-numeric'),(['events'],True),(['labels'],17306),
 (['result','kind'],'legacy_numeric_acceptance'),(['result','events'],True),
 (['result','original_semantic_ATOL_RTOL'],[1e-7,1e-7]),
 (['result','original_numeric_source_SHA256'],'0'*64),(['result','original_trajectory_source_SHA256'],'0'*64),
 (['result','guard_pass_alone_is_numerical_acceptance'],True),(['result','full_real_cohort_qualified'],True),
 (['result','active_task_switch_authorized'],True),(['result','original_numeric_function_restored'],False),
 (['result','raw_SQL_guard_pass','database_sha256'],'0'*64),
 (['result','trajectory_report','database_sha256'],'0'*64),
 (['result','trajectory_report','all_18_features_and_signed_targets_independently_recomputed'],False),
 (['result','trajectory_report','rtol'],1e-7),(['result','trajectory_report','paper_performance_complete'],True),
 (['result','request_and_recomputed_result_join','ordered_input_requests'],17306),
 (['result','request_and_recomputed_result_join','original_numeric_calls'],0),
 (['result','request_and_recomputed_result_join','original_numeric_calls'],True),
 (['result','request_and_recomputed_result_join','complete_ordered_request_stream_consumed'],False),
 (['result','request_and_recomputed_result_join','numeric_result_lookup_cache'],True),
 (['result','request_and_recomputed_result_join','tree_validation_lookup_cache'],True),
 (['result','request_and_recomputed_result_join','complete_result_stream_sha256'],'0'*64),
 (['result','request_and_recomputed_result_join','max_abs_error'],float('nan')),
 (['result','raw_SQL_guard_pass','actual_selected_operations'],0),
 (['result','request_and_recomputed_result_join','unique_raw_witnesses'],1),
 (['requests_SHA256'],'0'*64),(['results_SHA256'],'0'*64),
 (['tree_rewrite_proof','candidate_assert_count'],11),
 (['tree_rewrite_proof','reverse_transform_full_AST_equals_original'],False),
 (['original_floating_point_source_unchanged'],False),(['formal_same_resource_repeats'],True)]
passed=[]
for keys,value in tests:
 bad=copy.deepcopy(report);cursor=bad
 for key in keys[:-1]:cursor=cursor[key]
 cursor[keys[-1]]=value
 try:m.validate(bad,expected,requests,results)
 except (AssertionError,KeyError,ValueError):passed.append('.'.join(keys))
 else:raise AssertionError('tamper accepted:'+str(keys))
for name,q,r in [('truncated_requests',requests[:-32],results),('changed_results',requests,bytes([results[0]^1])+results[1:])]:
 try:m.validate(report,expected,q,r)
 except (AssertionError,KeyError,ValueError):passed.append(name)
 else:raise AssertionError(name)
diagnostic=copy.deepcopy(report)
diagnostic['result']['trajectory_report']['max_abs_error']=0.001
diagnostic['result']['request_and_recomputed_result_join']['max_abs_error']=0.001
m.validate(diagnostic,expected,requests,results)
result=dict(reader_SHA256=hashlib.sha256(raw).hexdigest(),reader_bytes=len(raw),positive_sealed0087_protocol_read=positive,
 negative_controls=passed,negative_controls_passed=len(passed),
 no_extra_absolute_error_ceiling_introduced=True,actual_numeric_or_model_execution=False,
 native_source_factor_and_cohort_qualification_still_required=True,new_task_submitted=False,
 existing_tasks_modified=False,full_cohort_qualified=False)
with (root/'controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    payload=dict(reader=base64.b64encode((H/'single_pass_report_contract.py').read_bytes()).decode())
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
    with (H/'single-pass-report-reader-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (H/'single-pass-report-reader-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
