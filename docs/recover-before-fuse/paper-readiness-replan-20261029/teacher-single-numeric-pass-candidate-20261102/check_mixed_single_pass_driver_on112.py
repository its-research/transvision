"""Source-closure and admission controls; no driver main or numerical calls."""
from pathlib import Path
import base64,json,shlex,subprocess
H=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import ast,base64,copy,hashlib,importlib.util,json,os,sys
p=json.load(sys.stdin);sys.dont_write_bytecode=True
root=Path('/home/lbin/rbf-mixed-single-pass-driver-source-controls-20261102');root.mkdir(exist_ok=False)
for name,value in p['sources'].items():
 assert Path(name).name==name
 raw=base64.b64decode(value,validate=True);compile(raw,name,'exec');(root/name).write_bytes(raw)
driver=root/'run_mixed_teacher_single_pass.py'
spec=importlib.util.spec_from_file_location('new_mixed_single_pass_driver_software_only',driver)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base_root=Path('/tmp/rbf-teacher3407-0036-source-readback-v3qjzub9/entry')
assert m.sha(base_root/'run_mixed_teacher_numeric.py')==m.BASE_SHA
assert m.sha(base_root/'candidate-input-manifest.json')=='235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'
base_files={q.name:m.sha(q) for q in base_root.iterdir() if q.is_file() and q.suffix in ('.py','.json')}
closure=dict(kind='teacher_single_pass_explicit_source_closure_v1',original_base_driver_SHA256=m.BASE_SHA,
 new_sources={name:m.sha(root/name) for name in p['sources']},base_files=base_files,
 original_semantic_ATOL_RTOL=[1e-8,1e-8],original_factor_ATOL_RTOL=[1e-4,1e-4],
 frozen_input_model_budget_unchanged=True,legacy_reports_and_manifests_rewritten=False)
lock=root/'source-lock-software-fixture.json'
def write(value):lock.write_text(json.dumps(value,indent=2)+'\n');return m.sha(lock)
pin=write(closure);assert m.source_lock(lock,pin,base_root)==closure
base=m.load_base(base_root)
manifest=base_root/'candidate-input-manifest.json';manifest_pin=m.sha(manifest)
data=base.read_manifest(manifest,manifest_pin)
assert len(data['rows'])==46 and data['independent_target_arithmetic_accepted'] is False
admission=dict(purpose='independent_teacher_single_pass_numeric',resource_admission_passed=True,
 input_manifest_sha256=manifest_pin,single_pass_source_closure_sha256=pin,container_image=m.IMAGE,
 new_CPU_RAM_thread_affinity_or_GPU_limits_added=False,CPU_affinity=sorted(os.sched_getaffinity(0)),
 reserved_shared_disk_bytes=0,GPU_visible=True)
m.validate_admission(admission,manifest_pin,pin)
rejected=[]
mutations=[(['kind'],'old'),(['original_base_driver_SHA256'],'0'*64),
 (['new_sources','single_pass_sequence_executor.py'],'0'*64),
 (['new_sources','single_pass_report_contract.py'],'0'*64),
 (['base_files','run_mixed_teacher_numeric.py'],'0'*64),
 (['original_semantic_ATOL_RTOL'],[1e-7,1e-7]),(['original_factor_ATOL_RTOL'],[1e-3,1e-3]),
 (['frozen_input_model_budget_unchanged'],False),(['legacy_reports_and_manifests_rewritten'],True)]
for keys,value in mutations:
 bad=copy.deepcopy(closure);cursor=bad
 for key in keys[:-1]:cursor=cursor[key]
 cursor[keys[-1]]=value;bad_pin=write(bad)
 try:m.source_lock(lock,bad_pin,base_root)
 except (AssertionError,KeyError,ValueError):rejected.append('source:'+'.'.join(keys))
 else:raise AssertionError('bad source closure accepted:'+str(keys))
for mode in ('missing_required_base','extra_source','path_traversal'):
 bad=copy.deepcopy(closure)
 if mode=='missing_required_base':bad['base_files'].pop('prepare_mixed_numeric_manifest.py')
 elif mode=='extra_source':bad['new_sources']['unbound.py']='0'*64
 else:bad['base_files']['../outside']='0'*64
 bad_pin=write(bad)
 try:m.source_lock(lock,bad_pin,base_root)
 except (AssertionError,KeyError,ValueError):rejected.append('source:'+mode)
 else:raise AssertionError(mode)
pin=write(closure)
for key,value in [('purpose','old'),('resource_admission_passed',False),('input_manifest_sha256','0'*64),
 ('single_pass_source_closure_sha256','0'*64),('container_image','wrong-image'),
 ('new_CPU_RAM_thread_affinity_or_GPU_limits_added',True),('CPU_affinity',[]),
 ('reserved_shared_disk_bytes',-1),('reserved_shared_disk_bytes',True)]:
 bad=copy.deepcopy(admission);bad[key]=value
 try:m.validate_admission(bad,manifest_pin,pin)
 except (AssertionError,KeyError,ValueError):rejected.append('admission:'+key+':'+str(value))
 else:raise AssertionError('bad admission accepted:'+key)
old_tree=ast.parse((base_root/'run_mixed_teacher_numeric.py').read_bytes())
new_tree=ast.parse(driver.read_bytes())
def factor_calls(tree):
 return [ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.Call)
  and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
  and n.func.value.id=='factors' and n.func.attr in ('load_references','verify_reference_files','verify_sequence')]
assert factor_calls(old_tree)==factor_calls(new_tree)
source=driver.read_text()
for forbidden in ('setrlimit','sched_setaffinity','os.environ','CUDA_VISIBLE_DEVICES','Task.enqueue','Task.clone'):
 assert forbidden not in source
result=dict(driver_SHA256=m.sha(driver),driver_bytes=driver.stat().st_size,
 new_sources=closure['new_sources'],original_base_SHA256=m.BASE_SHA,base_files_verified=len(base_files),
 original_read_manifest_reused_unchanged=True,original_46_row_manifest_metadata_checks_passed=True,
 original_factor_call_AST_unchanged=True,source_and_admission_negative_controls=rejected,
 negative_controls_passed=len(rejected),GPU_visibility_not_disabled=True,new_resource_limits_added=False,
 actual_driver_main_called=False,actual_native_stream_model_or_numeric_oracles_executed=False,
 current_physical_resources_not_admitted_by_fixture=True,frozen_image_runtime_not_qualified=True,
 new_task_submitted=False,existing_tasks_modified=False,full_cohort_qualified=False)
with (root/'controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    names=['run_mixed_teacher_single_pass.py','single_pass_sequence_executor.py','single_pass_report_contract.py','guarded_single_pass.py']
    payload=dict(sources={name:base64.b64encode((H/name).read_bytes()).decode() for name in names})
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
    with (H/'mixed-driver-source-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (H/'mixed-driver-source-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
