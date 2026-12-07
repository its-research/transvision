"""Actual frozen-image import and source-only supervisor gate checks on112."""
from pathlib import Path
import subprocess,json,shlex
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import subprocess,json,datetime
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');B=Path('/Volumes/Data/test/recover-before-fuse')
code=r"""
from pathlib import Path
import sys,json,os,hashlib,importlib.util
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/V2V-unit6-Linux-independent-route-candidate-20261101');sys.path.insert(0,str(D))
before={k:os.environ.get(k) for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES']}
import complete_unit6_pipeline_linux_once as supervisor
supervisor.bindings(False)
from qualified_query_cache_linux_entry import Q
assert not (Q/'full-unit0-control-terminal-readback.json').exists()
held=[]
for name,call in [('supervisor_runtime',supervisor.qualified_numeric_runtime)]:
 try:call()
 except FileNotFoundError as e:
  assert str(Q/'full-unit0-control-terminal-readback.json') in str(e);held.append(name)
 else:raise AssertionError('Missing complete history gate was bypassed')
spec=importlib.util.spec_from_file_location('Linux_six_checks_source',D/'run_complete_unit6_six_checks_linux.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
try:module.source_preflight()
except FileNotFoundError as e:
 assert str(Q/'full-unit0-control-terminal-readback.json') in str(e);held.append('six_check_source_preflight')
else:raise AssertionError('Missing historical bytes were bypassed')
spec=importlib.util.spec_from_file_location('Linux_terminal_reader_source',D/'collect_unit6_six_checks_linux.py');collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)
after={k:os.environ.get(k) for k in before};assert after==before
print(json.dumps(dict(frozen_image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb',original_frozen_source_bindings_passed=True,supervisor_six_checks_and_terminal_reader_imported=True,missing_complete_historical_sources_blocking_as_required=held,inherited_resource_environment_unchanged=True,numeric_or_model_executed=False,real_task_contacted=False,source_payload_transferred=False,complete_route_qualified=False)))
"""
cmd=['docker','run','--name','rbf-unit6-Linux-supervisor-source-controls-20261101','--gpus','all','--read-only','--mount','type=bind,src='+str(root/'namespace')+',dst='+str(B)+',readonly','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,capture_output=True,text=True)
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,Mac_computation=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=60)
with (D/'linux-supervisor-frozen-image-import-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (D/'linux-supervisor-frozen-image-import-controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
