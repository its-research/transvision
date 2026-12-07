"""Synthetic artifact-path/identity controls; no native/scientific execution."""
from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile

ROOT=Path('/home/lbin/rbf-single-pass-artifact-map-controls-20261102T1243')
source=ROOT/'single_pass_artifact_inventory.py'
raw=source.read_bytes();compile(raw,str(source),'exec')
spec=importlib.util.spec_from_file_location('artifact_map_software_only',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
root=Path(tempfile.mkdtemp(prefix='synthetic-',dir=ROOT))
attempt=root/'attempt';attempt.mkdir();out=attempt/'sequence-output';out.mkdir()
admission=root/'admission.json';admission.write_text('{"synthetic_admission":true}')
closure=root/'source-lock.json';closure.write_text('{"synthetic_source_lock":true}')
a_sha=m.pin(admission)['sha256'];c_sha=m.pin(closure)['sha256']
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value))
for name in m.OUTPUTS:
    p=out/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
start=dict(sequence_id='0036',pid=123,actual_driver_SHA256=m.DRIVER,
           supervisor_SHA256=m.SUPERVISOR,automatic_retry=False)
process=dict(start,process_terminal_observed=True,exit_code=0,
             supervisor_observation_failure=None,driver_source_SHA_rechecked=True,
             child_output_directory=str(out))
execution=dict(sequence='0036',failure=None,automatic_retry=False)
report=dict(kind='mixed_teacher_single_pass_independent_targets_v1',sequence_id='0036',
            actual_single_pass_driver_SHA256=m.DRIVER,resource_admission_SHA256=a_sha,
            single_pass_source_closure_SHA256=c_sha)
save(attempt/'child-start.json',start);save(attempt/'process.json',process)
(attempt/'child.log').write_text('synthetic; no actual child')
save(out/'execution.json',execution);save(out/'single-pass-independent-targets.json',report)
def run(**kw):
    return m.build(attempt,admission,closure,'0036',admission_sha256=kw.get('a',a_sha),closure_sha256=kw.get('c',c_sha))
positive=run()
assert len(positive['files'])==11
assert {r['path'] for r in positive['files']}==set(m.OUTPUTS)|set(m.SUPERVISED)|{'resource-admission.json','source-lock.json'}
assert positive['upload_performed'] is positive['whole_Task_terminal_claimed'] is False
rejected=[]
for key,value in [('pid',124),('sequence_id','0000'),('exit_code',1),
 ('process_terminal_observed',False),('driver_source_SHA_rechecked',False),
 ('actual_driver_SHA256','0'*64),('supervisor_SHA256','0'*64),
 ('supervisor_observation_failure','unknown'),('child_output_directory',str(root/'wrong'))]:
    bad=dict(process);bad[key]=value;save(attempt/'process.json',bad)
    try:run()
    except (AssertionError,KeyError):rejected.append(key)
    else:raise AssertionError('accepted '+key)
save(attempt/'process.json',process)
for name,args in [('admission_SHA',dict(a='0'*64)),('closure_SHA',dict(c='0'*64))]:
    try:run(**args)
    except AssertionError:rejected.append(name)
    else:raise AssertionError(name)
# A missing required stream cannot be hidden by publishing only producer JSON.
path=out/'single-pass-evidence/candidate-results.bin'
path.rename(path.with_suffix('.preserved-fixture'))
try:run()
except AssertionError:rejected.append('missing_required_result_stream')
else:raise AssertionError('missing stream accepted')
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
            compile_and_import_passed=True,synthetic_eleven_file_mapping_positive=True,
            negative_controls=rejected,actual_source_outputs_or_child_verified=False,
            actual_upload_or_Task_change=False,actual_numeric_or_model_execution=False,
            scientific_acceptance=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
