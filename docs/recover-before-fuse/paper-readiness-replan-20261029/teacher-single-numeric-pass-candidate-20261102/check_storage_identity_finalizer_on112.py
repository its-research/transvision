"""Original metadata-comparison protocol controls, not real storage observations."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
ROOT=Path('/home/lbin/rbf-mixed-storage-finalizer-controls-20261102')
source=ROOT/'finalize_mixed_same_database_storage_identity.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('storage_finalizer_source_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
helper=ROOT/'original_file_metadata_transport.py'
assert hashlib.sha256(helper.read_bytes()).hexdigest()==m.METADATA
spec=importlib.util.spec_from_file_location('unchanged_original_metadata_comparison',helper)
metadata=importlib.util.module_from_spec(spec);spec.loader.exec_module(metadata)
ids=[f'{i:04d}' for i in range(46)]
before=dict(kind='original_five_scope_database_current_file_metadata_only',
 at='2026-11-02T00:00:00+00:00',files=[dict(sequence=sid,
 original_database_reference=dict(path='/synthetic/'+sid,bytes=10,sha256='b'*64),
 observed_stat=dict(mode=33188,size=10,inode=i,device=1,nlink=1,uid=1000,gid=1000,mtime_ns=1,ctime_ns=1),
 symlink_components=[],source_payload_read=False) for i,sid in enumerate(ids)])
after=copy.deepcopy(before);after['at']='2026-11-02T00:00:03+00:00'
epoch=datetime.datetime.fromisoformat(before['at']).timestamp()
proof=dict(kind='mixed_teacher_full46_original_five_same_database_fields_join_v1',
 metadata_transport_source_SHA256=m.METADATA,database_metadata_before_SHA256='a'*64,
 all46_target_and_original_five_same_database_fields_joined=True,
 original_five_source_aware_reader_retained=True,original_legacy30_checks_executed_in_fresh_children=True,
 original_storage_metadata_finalization_required=True,fresh_before_after_original_storage_stability_checked=False,
 database_payloads_provided_by_this_transport=False,database_payload_SHA_rechecked=False,
 numerical_oracles_reexecuted=False,report_headers_rewritten=False,
 task_execution_and_terminal_transport_still_required=True,
 full_teacher_scientific_acceptance=False,priority_training_admitted=False,
 coverage=dict(sequences=46,events=7445,labels=5560061,factor_rows=223355),
 sequences=[dict(sequence_id=sid) for sid in ids],
 original_metadata_predicate_counts=dict(original_database_stat_calls=90,original_database_payload_reads=0),
 report_started_epoch=epoch+1,report_finished_epoch=epoch+2)
def run(p,b,a):return m.validate(p,b,a,metadata,'a'*64)
assert run(proof,before,after)['full_teacher_scientific_acceptance'] is False
cases=[
 ('wrong_metadata_source','p',('metadata_transport_source_SHA256',),'0'*64),
 ('wrong_before_SHA','p',('database_metadata_before_SHA256',),'0'*64),
 ('new_database_SHA_claim','p',('database_payload_SHA_rechecked',),True),
 ('premature_teacher','p',('full_teacher_scientific_acceptance',),True),
 ('transport_bypass','p',('task_execution_and_terminal_transport_still_required',),False),
 ('missing_stat_predicate','p',('original_metadata_predicate_counts','original_database_stat_calls'),89),
 ('database_payload_read','p',('original_metadata_predicate_counts','original_database_payload_reads'),1),
 ('wrong_factor_rows','p',('coverage','factor_rows'),223354),
 ('after_before_join_end','a',('at',),'2026-11-02T00:00:01+00:00'),
 ('changed_inode','a',('files',0,'observed_stat','inode'),999),
 ('changed_mtime','a',('files',0,'observed_stat','mtime_ns'),2),
 ('changed_reference','a',('files',0,'original_database_reference','sha256'),'c'*64),
]
rejected=[]
for name,group,keys,value in cases:
 objects=copy.deepcopy(dict(p=proof,b=before,a=after));cursor=objects[group]
 for key in keys[:-1]:cursor=cursor[key]
 cursor[keys[-1]]=value
 try:run(objects['p'],objects['b'],objects['a'])
 except (AssertionError,KeyError,ValueError):rejected.append(name)
 else:raise AssertionError(name)
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 source_compile_and_import_passed=True,unchanged_metadata_comparator_source_SHA256=m.METADATA,
 synthetic_full46_metadata_finalization_positive=True,negative_controls=rejected,
 actual_original_storage_metadata_observed=False,actual_original_report_join_executed=False,
 actual_native_or_numeric_execution=False,actual_teacher_or_priority_qualified=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
