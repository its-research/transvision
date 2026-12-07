"""Real frozen-source command preparation; synthetic admission, no execution."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import os
import tempfile

ROOT=Path('/home/lbin/rbf-single-pass-operation-controls-20261102')
source=ROOT/'single_pass_supervised_operation.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('operation_source_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
prepared=Path('/home/lbin/rbf-native0087-full-entry-preparation-20261102')
data=json.loads((prepared/'base/candidate-input-manifest.json').read_bytes())
row=next(r for r in data['rows'] if r['sequence_id']=='0000')
attempts=Path(tempfile.mkdtemp(prefix='not-executed-attempt-root-',dir=ROOT))
admission=ROOT/'synthetic-admission-not-resource-proof.json'
admission.write_text('{"purpose":"software-command-control-only"}')
settings=dict(kind='teacher_single_pass_operation_settings_v1',
 manifest=str(prepared/'base/candidate-input-manifest.json'),manifest_sha256=m.MANIFEST,
 source_lock=str(prepared/'candidate/source-lock.json'),
 source_lock_sha256='42c1bd27f6166f472a641a0f28273c2c428455c602cd51bb8c4ecda5bebfe9c2',
 resource_admission=str(admission),resource_admission_sha256=m.sha(admission),
 driver_directory=str(prepared/'candidate'),base_entry_root=str(prepared/'base'),
 archive_root='/home/lbin/rbf-teacher-numeric0087-reference-complete-20261028/archives',
 runtime_package='/home/lbin/rbf-teacher-source-load-restored-20261027T1246/base/runtime-and-references.tar.gz',
 reference_bundle='/home/lbin/rbf-teacher-numeric0087-reference-complete-20261028/references',
 attempt_root=str(attempts),sealed_legacy_sequences=['0087'])
env=dict(os.environ)
attempt,args=m.command(settings,row)
assert not attempt.exists() and list(attempts.iterdir())==[]
assert '--rank' not in args and args.count('--sequence')==2
assert args[args.index('--attempt')+1]==str(attempt)
child=args[args.index('--')+1:]
supervisor=prepared/'candidate/supervise_single_pass_sequence.py'
spec=importlib.util.spec_from_file_location('frozen_supervisor_command_only',supervisor)
supervised=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervised)
actual=supervised.child_command(prepared/'candidate/run_mixed_teacher_single_pass.py',child,
                               row['sequence_id'],attempt/'sequence-output')
assert actual[-1]==str(attempt/'sequence-output')
assert dict(os.environ)==env
rejected=[]
def reject(name,config,selected):
 try:m.command(config,selected)
 except (AssertionError,KeyError):rejected.append(name)
 else:raise AssertionError(name)
bad=copy.deepcopy(row);bad['rank']+=1
reject('rank_rewritten',settings,bad)
bad=copy.deepcopy(row);bad['source_task']='other'
reject('producer_rewritten',settings,bad)
bad=copy.deepcopy(settings);bad['sealed_legacy_sequences']=['0087','0000']
reject('already_sealed_sequence',bad,row)
bad=copy.deepcopy(settings);bad['source_lock_sha256']='0'*64
reject('source_lock_SHA',bad,row)
bad=copy.deepcopy(settings);bad['resource_admission_sha256']='0'*64
reject('admission_SHA',bad,row)
bad=copy.deepcopy(settings);bad['base_entry_root']=str(ROOT)
reject('manifest_base_root',bad,row)
(attempts/'0000-operation-request.json').write_text('{"synthetic_reserved_slot":true}')
reject('already_consumed_operation_slot',settings,row)
try:m.execute(dict(settings,outer_admission_and_execution_authority_verified=False),row)
except AssertionError:rejected.append('outer_authority_not_verified')
else:raise AssertionError('unverified outer scope accepted')
assert not attempt.exists() and dict(os.environ)==env
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 source_compile_and_import_passed=True,actual_frozen_manifest_and_supervisor_command_binding_passed=True,
 synthetic_admission_only=True,negative_controls=rejected,child_launches=0,
 operation_slots_consumed=0,actual_resource_or_execution_authority_qualified=False,
 actual_numeric_or_model_execution=False,existing_tasks_modified=False,scientific_acceptance=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
