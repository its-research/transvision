"""Compare baseline/metadata cache on three retained records in isolated jobs."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import qualify_guard_first_supervisor_linux_ssh112 as lifecycle

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

HARNESS=r'''
from pathlib import Path
import os,json,subprocess,hashlib
from guard_first_container_supervisor_candidate import supervise
parent=Path(__file__).resolve().parent
old=Path('/home/lbin/rbf-teacher-sequence0010-cached-numeric-20261015')
assert not Path('/proc/960886').exists()
pins=json.loads((parent/'source-pins.json').read_bytes())
image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
reports=[]
for mode in ['baseline','candidate']:
 r=parent/mode;r.mkdir();(r/'output').mkdir()
 for name in list(pins)+['source-pins.json']:os.link(parent/name,r/name)
 resources={'CPU_affinity':[1],'RAM_bytes':2*1024**3,'swap_bytes':0,'wall_seconds':60}
 raw=json.dumps({'resource_contract':resources,'scope':'3record metadata decode comparison only'},indent=2).encode();(r/'contract.json').write_bytes(raw)
 name=parent.name+'-'+mode
 policy={'kind':'rbf_exact_existing_container_wall_guard_v1','container_name':name,'image':image,
  'CPU':1,'network':'none','job_root':str(r),'contract_name':'contract.json',
  'contract_sha256':hashlib.sha256(raw).hexdigest(),'resource_key':'resource_contract','wall_seconds':60}
 cmd=['docker','run','--interactive','--pull=never','--name',name,'--user',str(os.getuid())+':'+str(os.getgid()),
  '--cpuset-cpus','1','--cpus','1','--memory','2g','--memory-swap','2g','--pids-limit','64',
  '--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
  '--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void',
  '--env','OMP_NUM_THREADS=1','--env','OPENBLAS_NUM_THREADS=1','--env','PYTHONDONTWRITEBYTECODE=1',
  '--mount','type=bind,src='+str(r)+',dst=/job,readonly','--mount','type=bind,src='+str(r/'output')+',dst=/output',
  '--mount','type=bind,src='+str(old/'runtime')+',dst=/runtime,readonly',
  '--mount','type=bind,src='+str(old/'namespace')+',dst=/Volumes/Data/test/recover-before-fuse,readonly',
  '--mount','type=bind,src='+str(old/'output/verification')+',dst=/retained,readonly',
  '--entrypoint','python3',image,'/job/job.py']
 result=supervise(root=r,command=cmd,policy_template=policy,
  request={'source_pins':pins,'metadata_cache':mode=='candidate'},
  guard_path=r/'exact_container_wall_guard.py',expected_guard_sha256=hashlib.sha256((r/'exact_container_wall_guard.py').read_bytes()).hexdigest())
 assert result['final_state']['ExitCode']==0
 report=json.loads((r/'output/profile.json').read_bytes());reports.append(report)
canonical=lambda v:json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
assert canonical([v['frozen_result'] for v in reports[0]['records']])==canonical([v['frozen_result'] for v in reports[1]['records']])
assert reports[1]['metadata_cache_info']['hits']>0
summary={'status':'completed','original_results_byte_equal':True,'sample_records_per_mode':3,
 'profile_seconds':[sum(v['seconds_with_profile'] for v in r['records']) for r in reports],
 'metadata_cache_info':reports[1]['metadata_cache_info'],
 'profile_sha256':[hashlib.sha256((parent/m/'output/profile.json').read_bytes()).hexdigest() for m in ['baseline','candidate']],
 'full_failed_sequence_retried':False,'whole_oracle_speedup_established':False,'scientific_acceptance':False}
(parent/'comparison.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
'''


def job_source():
    source=(HERE/'profile_three_retained_teacher_records.py').read_text()
    changes={
        'import cProfile':'import cProfile\nfrom contextlib import nullcontext\nfrom frozen_jump_json_cache_candidate import bind_jump_json_cache',
        'with cached.open_existing(DB,DB_SHA) as db:':
            "with cached.open_existing(DB,DB_SHA,max_cache_bytes=62*1024**2) as db, (bind_jump_json_cache(numeric.tree_module,manifest['files'][str(Path(numeric.tree_module.__file__).relative_to(R))]['sha256']) if request['metadata_cache'] else nullcontext()) as metadata_cache:",
        "'charged_steps':result['charged_steps']})":"'charged_steps':result['charged_steps'],'frozen_result':result})",
        'cache=db.rbf_witness_cache_info()':'cache=db.rbf_witness_cache_info()\n        metadata_info=metadata_cache.info() if metadata_cache is not None else None',
        "'cache_info':cache,":"'cache_info':cache,'metadata_cache_info':metadata_info,'legacy_payload_cache_cap_bytes':62*1024**2,'total_transport_cache_cap_bytes':64*1024**2,",
    }
    for before,after in changes.items():
        assert source.count(before)==1,before
        source=source.replace(before,after)
    compile(source,'isolated_three_record_json_comparison','exec')
    return source


if __name__=='__main__':
    out=HERE/'jump-json-three-record-comparison-launch-20261015.json'
    assert not out.exists()
    files={'job.py':job_source().encode(),'harness.py':HARNESS.encode(),
        'numeric-contract.json':(HERE/'sequence0010-cached-numeric-candidate-contract-20261015.json').read_bytes(),
        'oracle-sources.json':(HERE/'original-oracle-container-probe-files.json').read_bytes(),
        'frozen_jump_json_cache_candidate.py':(ROOT/'tools/event_track_v2x/frozen_jump_json_cache_candidate.py').read_bytes()}
    for name in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):files[name]=(HERE/name).read_bytes()
    pins={name:hashlib.sha256(raw).hexdigest() for name,raw in files.items()};files['source-pins.json']=json.dumps(pins).encode()
    deploy=lifecycle.DEPLOY.replace('assert 2 not in occupied','assert 1 not in occupied').replace('CPU2 task','CPU1 task').replace("'real_inputs_mounted':False","'real_inputs_mounted':True")
    value={'root':'/home/lbin/rbf-jump-json-three-record-comparison-20261015',
        'files':{name:{'data':base64.b64encode(raw).decode(),'sha256':hashlib.sha256(raw).hexdigest()} for name,raw in files.items()}}
    run=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',
        'lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
    record={'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,
        'source_pins':{name:spec['sha256'] for name,spec in value['files'].items()},
        'actual_retained_inputs_mounted_read_only':True,'per_mode_resources':'1CPU/2GiB/zeroSwap/60s/CUDAoff/networknone',
        'full_failed_sequence_retried':False,'scientific_acceptance':False}
    with out.open('x') as f:json.dump(record,f,indent=2)
    print(json.dumps(record))
    raise SystemExit(run.returncode)
