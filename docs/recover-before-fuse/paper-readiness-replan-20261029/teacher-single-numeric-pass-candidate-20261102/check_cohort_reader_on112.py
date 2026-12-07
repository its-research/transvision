"""Synthetic new-format/provenance and complete-coverage guards, no cohort run."""
from pathlib import Path
import base64,json,shlex,subprocess
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import base64,copy,hashlib,importlib.util,json,sys
p=json.load(sys.stdin);sys.dont_write_bytecode=True
root=Path('/home/lbin/rbf-single-pass-cohort-reader-controls-20261102');root.mkdir(exist_ok=False)
raw=base64.b64decode(p['source'],validate=True);compile(raw,'mixed_single_pass_cohort_reader.py','exec')
path=root/'mixed_single_pass_cohort_reader.py';path.write_bytes(raw)
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=load('new_cohort_reader_software_only',path)
reader_path=Path('/home/lbin/rbf-single-pass-report-reader-controls-20261102/single_pass_report_contract.py')
assert m.sha(reader_path)==m.READER_SHA;reader=load('new_protocol_stream_reader_software_only',reader_path)
manifest=Path('/tmp/rbf-teacher3407-0036-source-readback-v3qjzub9/entry/candidate-input-manifest.json')
assert m.sha(manifest)==m.MANIFEST_SHA;data=json.loads(manifest.read_bytes())
lock=Path('/home/lbin/rbf-mixed-single-pass-driver-source-controls-20261102/source-lock-software-fixture.json')
closure=json.loads(lock.read_bytes());closure_sha=m.sha(lock);m.validate_closure(closure)
rows,events,factors=m.expected_rows(data)
binding=dict(checkpoint_sha256=data['published_plan']['checkpoint']['sha256'],final_model_sha256=data['published_plan']['final_refit_model_sha256'],
 numeric_reference_admission_sha256=data['published_plan']['numeric_reference_admission_sha256'],
 submitted_plan_sha256=hashlib.sha256(m.canonical(data['published_plan'])).hexdigest(),per_sequence_rows=factors,reference_rows=223355)
old17=['0001','0004','0005','0008','0010','0016','0018','0022','0023','0025','0029','0030','0032','0033','0034','0035','0036']
partition={'restored112_payload_cache':['0087'],'3090_jumps_once':old17,
 'single_numeric_pass_v1':sorted(set(rows)-set(old17)-{'0087'})}
metrics=[]
for sid,row in rows.items():
 protocol=next(k for k,ids in partition.items() if sid in ids)
 metrics.append(dict(sequence_id=sid,protocol=protocol,events=len(events[sid]),labels=row['serialized_counts']['labels'],
  factor_rows=factors[sid],source_task=row['source_task'],database_sha256=next(x for x in row['storage']['members'] if x['path'].endswith('.sqlite'))['sha256'],common_factor_reference=binding))
coverage=m.validate_coverage(metrics,data,partition);assert coverage['sequences']==46
rejections=[]
variants=[]
variants.append(('missing_report',metrics[:-1],partition))
bad=copy.deepcopy(metrics);bad[-1]=copy.deepcopy(bad[0]);variants.append(('duplicate_sequence',bad,partition))
for key,value in [('events',0),('labels',True),('factor_rows',0),('source_task','wrong'),('database_sha256','0'*64),('protocol','unknown'),('common_factor_reference',{})]:
 bad=copy.deepcopy(metrics);bad[0][key]=value;variants.append(('coverage:'+key,bad,partition))
bad_partition=copy.deepcopy(partition);bad_partition['single_numeric_pass_v1'].append(old17[0]);variants.append(('duplicate_partition',metrics,bad_partition))
bad_partition=copy.deepcopy(partition);bad_partition['restored112_payload_cache']=[];variants.append(('missing_pilot_partition',metrics,bad_partition))
for name,values,parts in variants:
 try:m.validate_coverage(values,data,parts)
 except (AssertionError,KeyError,ValueError):rejections.append(name)
 else:raise AssertionError(name)
# This individual new-report fixture intentionally uses0087 sealed digest bytes.
# Its outer native/factor/driver fields are synthetic, never real execution proof.
sid='0087';row=rows[sid];database=next(x for x in row['storage']['members'] if x['path'].endswith('.sqlite'))['sha256']
original=Path('/home/lbin/rbf-teacher-single-numeric-pass-source-candidate-20261102/output/once')
candidate_raw=(original/'candidate-report.json').read_bytes()
assert hashlib.sha256(candidate_raw).hexdigest()=='6aac033f1e9055a91588b3585a48c99193e88aaa506acb03fa06bd16063322ac'
candidate=json.loads(candidate_raw);original_database=candidate['result']['raw_SQL_guard_pass']['database_sha256']
candidate['result']['raw_SQL_guard_pass']['database_sha256']=database
candidate['result']['trajectory_report']['database_sha256']=database
assert candidate['events']==len(events[sid]) and candidate['labels']==row['serialized_counts']['labels']
requests=(original/'candidate-requests.bin').read_bytes();results=(original/'candidate-results.bin').read_bytes()
checked=reader.validate(candidate,dict(events=len(events[sid]),labels=row['serialized_counts']['labels'],database_sha256=database),requests,results)
def artifact(name,body):
 q=root/name;q.write_bytes(body);return dict(path=str(q),bytes=len(body),sha256=hashlib.sha256(body).hexdigest())
evidence=dict(candidate_report=artifact('candidate-report-fixture.json',(json.dumps(candidate,indent=2)+'\n').encode()),
 requests=artifact('requests-fixture.bin',requests),results=artifact('results-fixture.bin',results))
target=dict(kind='teacher_single_pass_sequence_target_protocol_v1',sequence_id=sid,
 database_identity=dict(database_sha256=database,sequence_id=sid,events=len(events[sid])),single_pass_source_SHA256=m.HELPER_SHA,
 reader_source_SHA256=m.READER_SHA,sequence_executor_source_SHA256=m.EXECUTOR_SHA,original_frozen_entry_SHA256=m.ENTRY_SHA,
 native_source_and_model_provenance_still_required=True,original_factor_parity_still_required=True,source_and_full46_six_scope_join_still_required=True,
 scientific_acceptance=False,priority_training_admitted=False,full46_teacher_accepted=False,active_task_switch_authorized=False,
 protocol_report=candidate,protocol_field_and_stream_readback=checked)
source=row['source_task'];expectation=data['source_expectation_sha256_by_producer'][source]
report=dict(kind='mixed_teacher_single_pass_independent_targets_v1',sequence_id=sid,source_task=source,collection_task=data['collection_task'],rank=row['rank'],
 manifest_sha256=m.MANIFEST_SHA,archive_sha256=row['archive_sha256'],original_base_driver_SHA256=m.BASE_SHA,actual_single_pass_driver_SHA256=m.DRIVER_SHA,
 single_pass_source_closure_SHA256=closure_sha,resource_admission_SHA256='1'*64,legacy_driver_entrypoint_executed=False,legacy_report_headers_rewritten=False,
 full46_teacher_accepted=False,priority_training_admitted=False,scientific_acceptance=False,original_frozen_entry_sha256=m.ORIGINAL_ENTRY_SHA,
 verification_entry_sha256=m.ENTRY_SHA,verification_reader_sha256=m.VERIFICATION_READER_SHA,submitted_plan_sha256=binding['submitted_plan_sha256'],
 source_provenance=dict(source_task=source,exact_source_model_cache_protocol_binding=True,runtime_source_files=len(data['source_bindings']['expected_runtime_sources_by_producer'][source])),
 source_expectation_sha256=expectation,single_pass_targets=target,native_streams=dict(all_original_streams_and_commit_chains_verified=True,sequence_id=sid,events=len(events[sid]),
 labels=row['serialized_counts']['labels'],database_sha256=database,runtime_source_expectation_sha256=expectation),factor_entry_sha256=m.FACTOR_ENTRY_SHA,
 original_factors=dict(factor_oracle_sha256=m.FACTOR_SHA,sequence_id=sid,database_sha256=database,atol=1e-4,rtol=1e-4,max_abs_error=0.0,rows=factors[sid],reference_binding=binding))
record=dict(sequence_id=sid,protocol='single_numeric_pass_v1',evidence=evidence)
new_metric=m.validate_new(report,record,row,data,m.MANIFEST_SHA,closure,closure_sha,root,reader)
assert new_metric['labels']==17307 and new_metric['factor_rows']==442
tests=[(['kind'],'old'),(['source_task'],'wrong'),(['manifest_sha256'],'0'*64),(['archive_sha256'],'0'*64),
 (['actual_single_pass_driver_SHA256'],'0'*64),(['original_base_driver_SHA256'],'0'*64),(['single_pass_source_closure_SHA256'],'0'*64),
 (['resource_admission_SHA256'],'invalid'),(['legacy_driver_entrypoint_executed'],True),(['legacy_report_headers_rewritten'],True),
 (['scientific_acceptance'],True),(['source_provenance','exact_source_model_cache_protocol_binding'],False),
 (['single_pass_targets','database_identity','database_sha256'],'0'*64),(['single_pass_targets','reader_source_SHA256'],'0'*64),
 (['single_pass_targets','sequence_executor_source_SHA256'],'0'*64),(['single_pass_targets','protocol_field_and_stream_readback','sequence_scientific_acceptance'],True),
 (['native_streams','all_original_streams_and_commit_chains_verified'],False),(['native_streams','labels'],0),
 (['original_factors','rows'],0),(['original_factors','rtol'],1e-3),(['original_factors','factor_oracle_sha256'],'0'*64),
 (['original_factors','reference_binding','final_model_sha256'],'0'*64),(['original_factors','max_abs_error'],float('nan'))]
for keys,value in tests:
 bad=copy.deepcopy(report);cursor=bad
 for key in keys[:-1]:cursor=cursor[key]
 cursor[keys[-1]]=value
 try:m.validate_new(bad,record,row,data,m.MANIFEST_SHA,closure,closure_sha,root,reader)
 except (AssertionError,KeyError,ValueError):rejections.append('new:'+'.'.join(keys))
 else:raise AssertionError('new report tamper accepted:'+str(keys))
bad=copy.deepcopy(record);bad['evidence']['results']['path']='../escape'
try:m.validate_new(report,bad,row,data,m.MANIFEST_SHA,closure,closure_sha,root,reader)
except (AssertionError,KeyError,ValueError):rejections.append('new:stream_path_escape')
else:raise AssertionError('path escape accepted')
result=dict(reader_SHA256=hashlib.sha256(raw).hexdigest(),reader_bytes=len(raw),
 original_manifest_SHA_verified=True,synthetic_46_coverage=coverage,synthetic_new_report_fields_validated=True,
 synthetic_outer_headers_not_actual_driver_output=True,database_SHA_rebound_in_fixture=(database!=original_database),
 rejected_cases=rejections,rejected_case_count=len(rejections),actual_join_records_called=False,
 actual_legacy_family_children_executed=False,actual_models_or_numerical_oracles_executed=False,
 actual_46_cohort_not_qualified=True,terminal_transport_and_same_database_five_scope_join_still_required=True,
 existing_tasks_modified=False,new_tasks_submitted=False)
with (root/'controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(dict(source=base64.b64encode((H/'mixed_single_pass_cohort_reader.py').read_bytes()).decode())),capture_output=True,text=True)
    with (H/'cohort-reader-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (H/'cohort-reader-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
