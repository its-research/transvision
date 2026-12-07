"""Transport source code only; compile and read source arrays on112."""
from pathlib import Path
import json,subprocess,shlex
D=Path(__file__).absolute().parent
remote=r'''
from pathlib import Path
import sys,json,subprocess,datetime
root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101');stage=root/'unit6-original-scorer-input-stage-structured';assert not stage.exists()
code=r"""
from pathlib import Path
import importlib.util,json,sys,shutil,numpy as np,datetime
V=Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023');src=V/'ubuntu26-full-replay-20261025/verify_collected_case_provenance_fix_candidate.py'
spec=importlib.util.spec_from_file_location('original_case_driver',src);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.require_frozen_inputs();u,ck,source,binding,case=m.select_case(6)
sys.path.insert(0,str(V/'unrestricted-112-candidate'));import verify_raw_context as helper
n=case['rows'];assert n==38754 and u['events']==304
floor=8*1024**3+case['scorer_inputs']['bytes'];assert shutil.disk_usage('/input-stage').free>floor
output=Path('/input-stage/original-scorer-inputs.npz');helper.materialize_inputs(binding,case,output)
assert helper.sha(output)==case['scorer_inputs']['sha256']
with np.load(output,allow_pickle=False) as z:
 shapes={k:list(z[k].shape) for k in ['features','mean','covariance','contexts','lengths']}
 assert shapes['features']==[n,203] and shapes['mean']==[n,9] and shapes['covariance']==[n,9,9] and shapes['lengths']==[n]
 assert len(shapes['contexts'])==2 and shapes['contexts'][0]==n
assert 'torch' not in sys.modules
m.require_frozen_inputs()
r=dict(at=datetime.datetime.now().astimezone().isoformat(),unit_index=6,events=304,rows=n,NPZ_bytes=output.stat().st_size,NPZ_SHA256=helper.sha(output),NPZ_shapes=shapes,original_materialize_inputs_called=True,original_scorer_archive_binding_checked=True,full_scorer_input_byte_binding_passed=True,semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],model_or_numeric_oracle_executed=False,numeric_attempt_consumed=False,new_CPU_RAM_thread_limits=False,GPU_disabled=False)
Path('/input-stage/source-preflight.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
"""
compile(code,'unit6-source-input-preflight.py','exec');stage.mkdir();(stage/'executed-source.py').write_text(code)
cmd=['docker','run','--name','rbf-unit6-original-scorer-input-structured-preflight-20261101','--read-only','--network=none','--user=1000:1000','--gpus','all','--mount','type=bind,src='+str(root/'namespace')+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(stage)+',dst=/input-stage','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,capture_output=True);(stage/'stdout.log').write_bytes(r.stdout);(stage/'stderr.log').write_bytes(r.stderr)
print(json.dumps(dict(exit=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode(),source_stage=str(stage),source_compiled_on112_before_container_run=True,failed_shell_quote_attempt_preserved=True,numeric_oracle_attempt_consumed=False)))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input='',capture_output=True,text=True,timeout=180)
with (D/'unit6-original-scorer-input-structured-preflight.json').open('x') as f:json.dump(dict(SSH_exit=r.returncode,stdout=r.stdout,stderr=r.stderr,Mac_computation=False),f,indent=2)
assert r.returncode==0,r.stderr
print(r.stdout)
