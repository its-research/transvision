"""Remote software controls; never launch the new native0087 attempt."""
from pathlib import Path
import base64
import json
import shlex
import subprocess
HERE=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import ast,base64,copy,hashlib,importlib.util,json,sys
p=json.load(sys.stdin)
root=Path('/home/lbin/rbf-native0087-outer-software-controls-20261102');root.mkdir(exist_ok=False)
raw=base64.b64decode(p['controller'],validate=True);compile(raw,'controller.py','exec')
path=root/'controller.py';path.write_bytes(raw)
spec=importlib.util.spec_from_file_location('software_only_native_controller',path)
controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
compile(controller.REMOTE,'nested_remote_controller','exec')
prepared=Path('/home/lbin/rbf-native0087-full-entry-preparation-20261102')
entry=prepared/'candidate/native0087_qualification_once.py'
spec=importlib.util.spec_from_file_location('software_only_native_scope',entry)
scope=importlib.util.module_from_spec(spec);spec.loader.exec_module(scope)
pin='d8807e48a89142a26ef7c7b55a24bcc9136c018dc715f4a7baa0c40de8b4a487'
assert hashlib.sha256((prepared/'qualification-input-lock.json').read_bytes()).hexdigest()==pin
grant=dict(scope=scope.SCOPE,approved=True,direct_human_reply_received=True,execution_count=1,
 qualification_input_lock_SHA256=pin,sequence='0087',events=20,labels=17307,
 semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],automatic_retry=False,
 live_task_switch_authorized=False,new_resource_caps_or_GPU_disabling_authorized=False)
scope.authority(grant,pin);passed=[]
for key,value in [('scope','old_helper_scope'),('approved',False),('direct_human_reply_received',False),
 ('execution_count',2),('execution_count',True),('qualification_input_lock_SHA256','0'*64),
 ('sequence','0000'),('events',19),('labels',17306),('semantic_ATOL_RTOL',[1e-7,1e-7]),
 ('factor_ATOL_RTOL',[1e-3,1e-3]),('automatic_retry',True),('live_task_switch_authorized',True),
 ('new_resource_caps_or_GPU_disabling_authorized',True)]:
 bad=copy.deepcopy(grant);bad[key]=value
 try:scope.authority(bad,pin)
 except (AssertionError,KeyError):passed.append(key)
 else:raise AssertionError('accepted invalid scope '+key)
s=controller.REMOTE
assert s.index("if active or gpu_processes")<s.index("save(root/'numeric-request.json'")<s.index('run=subprocess.run(cmd')
assert s.index("if info['State']['Running']")<s.index("save(root/'terminal-collection-request.json'")
for forbidden in ('--cpus','--memory','--cpuset','--pids-limit','CUDA_VISIBLE_DEVICES','NVIDIA_VISIBLE_DEVICES',"'stop'","'restart'","'kill'",'--rm'):
 assert forbidden not in s,forbidden
assert "'--gpus','all'" in s and "'--restart=no'" in s
assert "scope.authority(grant,p['qualification_plan_SHA256'])" in s
assert "size<=32*1024**2 and total<=64*1024**2" in s
assert 'large_inputs_not_transferred_or_deleted=True' in s
assert "row['data']=base64.b64encode(path.read_bytes()).decode()" in raw.decode()
assert 'all_saved_files_SHA_verified_on112=True' in raw.decode()
result=dict(controller_SHA256=hashlib.sha256(raw).hexdigest(),
 scope_entry_SHA256=hashlib.sha256(entry.read_bytes()).hexdigest(),qualification_plan_SHA256=pin,
 outer_and_nested_source_compile_passed=True,synthetic_scope_positive_passed=True,
 authority_rejections=passed,authority_rejections_passed=len(passed),
 hold_before_attempt_marker_and_launch_verified=True,live_container_hold_before_collection_verified=True,
 no_added_caps_or_GPU_mask_or_Task_mutation_in_controller=True,saved_reverse_SHA_transport_present=True,
 actual_remote_controller_executions=0,actual_Docker_queries_or_launches=0,
 actual_numeric_or_models_executed=False,actual_qualification_authorized=False)
with (root/'controls.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
'''
def main():
    p=dict(controller=base64.b64encode((HERE/'control_native0087_qualification_on112_once.py').read_bytes()).decode())
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112',
        'python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(p),capture_output=True,text=True)
    with (HERE/'native0087-outer-software-controls-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f)
    assert r.returncode==0,r.stderr
    with (HERE/'native0087-outer-software-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
    print(r.stdout)
if __name__=='__main__':main()
