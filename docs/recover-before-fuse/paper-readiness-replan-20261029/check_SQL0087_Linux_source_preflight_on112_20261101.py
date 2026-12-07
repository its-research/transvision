"""Actual Linux source/input preflight only; no verify_database invocation."""
from pathlib import Path
import subprocess,json,shlex
P=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import subprocess,json,datetime
root=Path('/home/lbin/rbf-approved-SQL0087-Linux-candidate-20261101');B=Path('/Volumes/Data/test/recover-before-fuse')
code=r"""
from pathlib import Path
import sys,json,os,importlib.util
D=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/SQL0087-Linux-port-candidate-20261101');sys.path.insert(0,str(D));import full0087_pair_once as pair
assert pair.cache.sha(pair.__file__)=='3a48a1b881228dcb0cfabae38bcff845ba647af1b8edb7a014cc2462a4c03e7a'
assert pair.cache.sha(D/'full0087-pair-preparation.json')=='e7fcde778f0200e39f307b6521b0a572a3bb2d288229c79d7f9df56b10e1af0d'
before=dict(os.environ);prep=pair.checked_preparation()
spec=importlib.util.spec_from_file_location('same_frozen_original_SQL0087_oracle',prep['sources']['oracle']['path']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
kernel=module.Kernel;pools=pair.observed_thread_pools(prep)
with pair.cache.bind_original_kernel_io(module) as proof:
 assert module.Kernel.groups is kernel.groups and module.Kernel.outputs is kernel.outputs
assert module.Kernel is kernel and proof['module_restored']
assert proof['cached_numeric_results'] is False and proof['cached_groups_or_validation_results'] is False
assert before==dict(os.environ) and pools==pair.observed_thread_pools(prep)
assert not pair.OUTPUT.exists()
import read_full0087_pair
assert read_full0087_pair.pair is pair
print(json.dumps(dict(original_frozen_oracle_and_raw_SQL_cache_sources_SHA_passed=True,actual_same_original_database_SHA_passed=True,original_kernel_numeric_code_objects_unchanged=True,IO_wrapper_only_installed_and_restored_without_database_access=True,NumPy=prep['runtime']['numpy_version'],observed_thread_pools=pools,inherited_environment_and_threads_unchanged=True,expected=prep['expected'],original_ATOL_RTOL=prep['ATOL_RTOL'],old_Mac_platform_not_masked=True,independent_reader_imported=True,verify_database_or_model_called=False,real_full_pair_attempt_consumed=False,formal_same_resource_performance_qualified=False)))
"""
r=subprocess.run(['docker','run','--name','rbf-SQL0087-Linux-source-input-preflight-20261101','--gpus','all','--read-only','--mount','type=bind,src='+str(root/'namespace')+',dst='+str(B)+',readonly','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code],capture_output=True,text=True)
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,Mac_computation=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],capture_output=True,text=True,timeout=60)
out=P/'SQL0087-Linux-port-candidate-20261101'
with (out/'source-input-preflight-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,Mac_computation=False),f)
assert r.returncode==0,r.stderr
result=json.loads(r.stdout)
with (out/'source-input-preflight-on112.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
