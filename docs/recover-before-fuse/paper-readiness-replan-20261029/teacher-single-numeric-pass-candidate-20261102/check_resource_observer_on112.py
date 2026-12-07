"""GPU text protocol/source controls; no live SDK/NVML/proc observation."""
from pathlib import Path
import ast,hashlib,importlib.util,json
ROOT=Path('/home/lbin/rbf-single-pass-resource-observer-controls-20261102')
path=ROOT/'observe_single_pass_whole_host_resources.py'
raw=path.read_bytes();compile(raw,str(path),'exec')
spec=importlib.util.spec_from_file_location('resource_observer_source_only',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
visible='0, GPU-b\n1, GPU-a\n'
proc=['Device Minor: 0\nGPU UUID: GPU-a\n','Device Minor: 1\nGPU UUID: GPU-b\n']
observed=m.parse_GPU_observations(visible,'',proc)
assert observed==({'0':'GPU-b','1':'GPU-a'},[],{'0':'GPU-a','1':'GPU-b'})
active=m.parse_GPU_observations(visible,'GPU-a\nGPU-a\n',proc)
assert active[1]==['GPU-a','GPU-a']
cases=[
 ('duplicate_index','0, GPU-a\n0, GPU-b','',proc),
 ('duplicate_visible_UUID','0, GPU-a\n1, GPU-a','',proc),
 ('nonascii_index','٠, GPU-a','',proc),
 ('malformed_visible_row','0 GPU-a','',proc),
 ('malformed_active_UUID',visible,'not-a-GPU',proc),
 ('missing_proc_minor',visible,'',['GPU UUID: GPU-a']),
 ('duplicate_proc_minor',visible,'',[proc[0],proc[0]]),
 ('duplicate_proc_UUID',visible,'',[proc[0],'Device Minor: 1\nGPU UUID: GPU-a']),
 ('empty_proc',visible,'',[]),
 ('empty_visible','','',proc),
]
rejected=[]
for name,v,a,p in cases:
 try:m.parse_GPU_observations(v,a,p)
 except (AssertionError,KeyError,ValueError):rejected.append(name)
 else:raise AssertionError(name)
source=raw.decode();tree=ast.parse(raw)
for name in ('CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES','setrlimit','sched_setaffinity',
             'Task.init','Task.enqueue','Task.clone','Task.stop','Task.reset'):
 assert name not in source,name
assert 'observed_epoch=began' in source
assert "assert task.id==task_id and task.data.last_worker==worker and status()=='in_progress'" in source
assert "assert task.data.to_dict()['container']['image']==image" in source
assert "resource_settings_modified_by_observer=False" in source
assert 'CPU_affinity_is_not_measured_parallel_CPU_consumption=True' in source
result=dict(source_SHA256=hashlib.sha256(raw).hexdigest(),source_bytes=len(raw),
 compile_and_import_passed=True,synthetic_GPU_reordering_positive=True,
 multiple_process_same_GPU_observation_preserved=True,negative_controls=rejected,
 actual_observe_called=False,actual_SDK_NVML_or_proc_observations_acquired=False,
 actual_resources_or_execution_authority_qualified=False,actual_numeric_or_models_executed=False,
 Task_or_resource_settings_modified=False)
with (ROOT/'controls.json').open('x') as handle:json.dump(result,handle,indent=2)
print(json.dumps(result))
