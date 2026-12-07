"""Linux source/coverage controls only; no original report/numeric execution."""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json

ROOT=Path('/home/lbin/rbf-mixed-same-database-metadata-cli-controls-20261102')
path=ROOT/'join_mixed_single_pass_same_database.py'
raw=path.read_bytes()
compile(raw,str(path),'exec')
spec=importlib.util.spec_from_file_location('same_database_source_only',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ids=[f'{i:04d}' for i in range(46)]
data=dict(rows=[dict(sequence_id=sid,source_task='producer') for sid in ids],
          input_model='frozen', verification_source_chain={'new':'source'},driver_pins={'new':'pin'})
old=copy.deepcopy(data);old['verification_source_chain']={'old':'source'};old['driver_pins']={'old':'pin'}
targets=[dict(sequence_id=sid) for sid in ids]
five=copy.deepcopy(targets)
assert m.require_same_cohort(data,old,targets,five)==ids
cases=[]
def reject(name,a,b,c,d):
    try:m.require_same_cohort(a,b,c,d)
    except (AssertionError,KeyError):cases.append(name)
    else:raise AssertionError('accepted '+name)
changed=copy.deepcopy(old);changed['rows'][0]['source_task']='other'
reject('producer_identity',data,changed,targets,five)
changed=copy.deepcopy(old);changed['input_model']='different'
reject('input_model',data,changed,targets,five)
reject('missing_target',data,old,targets[:-1],five)
reject('duplicate_target',data,old,targets[:-1]+[targets[0]],five)
reject('missing_five',data,old,targets,five[:-1])
reject('duplicate_five',data,old,targets,five[:-1]+[five[0]])
changed=copy.deepcopy(five);changed[-1]['sequence_id']='9999'
reject('different_five_sequence',data,old,targets,changed)
small=copy.deepcopy(data);small['rows']=small['rows'][:-1]
smallold=copy.deepcopy(old);smallold['rows']=smallold['rows'][:-1]
reject('partial_cohort',small,smallold,targets[:-1],five[:-1])
five_refs=[dict(sequence_id=sid,receipt=dict(path='/synthetic/'+sid,sha256='a'*64)) for sid in ids]
receipts={row['receipt']['path']:dict(original_database=dict(path='/synthetic-database/'+row['sequence_id'],
          bytes=123,sha256='b'*64)) for row in five_refs}
observation=dict(kind='original_five_scope_database_current_file_metadata_only',files=[dict(
 sequence=row['sequence_id'],receipt_reference=row['receipt'],
 original_database_reference=receipts[row['receipt']['path']]['original_database']) for row in five_refs])
reader=lambda ref:receipts[ref['path']]
assert len(m.metadata_references(five_refs,observation,reader))==46
for name,change in [
 ('metadata_missing_sequence',lambda value:value['files'].pop()),
 ('metadata_duplicate_sequence',lambda value:value['files'].__setitem__(-1,copy.deepcopy(value['files'][0]))),
 ('metadata_receipt_binding',lambda value:value['files'][0]['receipt_reference'].__setitem__('sha256','c'*64)),
 ('metadata_database_binding',lambda value:value['files'][0]['original_database_reference'].__setitem__('bytes',124)),
]:
 changed=copy.deepcopy(observation);change(changed)
 try:m.metadata_references(five_refs,changed,reader)
 except (AssertionError,KeyError):cases.append(name)
 else:raise AssertionError(name)
source=raw.decode();tree=ast.parse(raw)
calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
for owner,name in [('original','cross_scope'),('bridge','join_new_target'),('five_reader','five_report_values')]:
    assert sum(isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
               and n.func.value.id==owner and n.func.attr==name for n in calls)==1
assert "child = subprocess.run(command, capture_output=True, text=True)" in source
assert "all46_target_and_original_five_same_database_fields_joined=True" in source
assert "task_execution_and_terminal_transport_still_required=True" in source
assert "full_teacher_scientific_acceptance=False" in source
assert 'with metadata.installed(original,before,expected_metadata)' in source
assert 'original_storage_metadata_finalization_required=True' in source
assert 'database_payload_SHA_rechecked=False' in source
for forbidden in ('setrlimit','sched_setaffinity','CUDA_VISIBLE_DEVICES','Task.enqueue','Task.clone','verify_targets('):
    assert forbidden not in source
result=dict(entry_SHA256=hashlib.sha256(raw).hexdigest(),entry_bytes=len(raw),
    Linux_source_compile_and_import_passed=True,synthetic_full46_identity_positive=True,
    identity_rejections=cases,synthetic46_metadata_receipt_reference_binding_positive=True,
    original_metadata_view_source_pin=m.METADATA,
    explicit_original_and_new_protocol_call_paths_present=True,
    actual_main_or_original_report_readers_called=False,actual_fresh_legacy30_children_started=False,
    actual_numeric_or_models_executed=False,actual_full46_same_database_join_qualified=False,
    execution_transport_and_teacher_acceptance_not_inferred=True)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
