"""Software-only input partition/source controls, no archive/model execution."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

root=Path(__file__).absolute().parent;source=root/'check_staged_single_pass_inputs.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('input_audit_software_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
manifest=Path('/home/lbin/rbf-native0087-full-entry-preparation-20261102/base/candidate-input-manifest.json')
assert m.digest(manifest)==m.MANIFEST
data=json.loads(manifest.read_bytes());env=dict(os.environ)
rows=m.pending_rows(data,['0087']);assert len(rows)==45
assert all(r in data['rows'] for r in rows)
subset=['0087','0000','0002'];rows=m.pending_rows(data,subset)
assert len(rows)==43 and {r['sequence_id'] for r in rows}.isdisjoint(subset)
rejected=[]
def reject(name,records,sealed):
    try:m.pending_rows(records,sealed)
    except AssertionError:rejected.append(name)
    else:raise AssertionError(name)
reject('missing_0087',data,[])
reject('duplicate_sealed',data,['0087','0087'])
reject('unknown_sealed',data,['0087','9999'])
reject('all_sealed_no_pending',data,[r['sequence_id'] for r in data['rows']])
bad=copy.deepcopy(data);bad['rows'].pop();reject('missing_manifest_row',bad,['0087'])
bad=copy.deepcopy(data);bad['rows'][-1]=bad['rows'][0];reject('duplicate_manifest_row',bad,['0087'])
tree=ast.parse(raw)
child=next(node.value for node in ast.walk(tree) if isinstance(node,ast.Assign)
           and any(isinstance(t,ast.Name) and t.id=='code' for t in node.targets))
child_source=ast.literal_eval(child);compile(child_source,'<fresh-producer-input-check>','exec')
assert 'm.producer_check' in child_source and 'source_SHA256' in child_source
for function in ('audit','producer_check'):
    assert any(isinstance(n,ast.FunctionDef) and n.name==function for n in tree.body)
assert dict(os.environ)==env
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 actual_frozen_manifest_SHA_and_partition_passed=True,
 negative_controls=rejected,fresh_producer_child_program_compiles=True,
 actual_audit_or_producer_check_executed=False,original_archive_body_read=False,
 actual_reference_preflight_executed=False,numeric_or_model_execution=False,
 live_resource_or_execution_authority_admitted=False,existing_tasks_modified=False,
 scientific_acceptance=False)
with (root/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
