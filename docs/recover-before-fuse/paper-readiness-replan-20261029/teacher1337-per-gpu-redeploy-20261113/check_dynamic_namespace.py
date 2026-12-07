"""One ClearML task, one container, four GPU-bound processes, like teacher2027.

This entry admits the scheduling and restricted CPU verification stages using
synthetic inputs. It does not run or accept scientific sequences.
"""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from clearml import Task

GPU_PROBE = """
import json,os
from pathlib import Path
import torch
assert torch.cuda.device_count()==1
torch.cuda.set_device(0)
value=torch.arange(32,device='cuda',dtype=torch.float64).sum().item()
assert value==496
props=torch.cuda.get_device_properties(0)
print(json.dumps(dict(rank=int(os.environ['RBF_RANK']),visible=os.environ['CUDA_VISIBLE_DEVICES'],
                     uuid=str(props.uuid),synthetic_sum=value)),flush=True)
"""

VERIFIER = """
import json,os,socket,sys
from pathlib import Path
import numpy as np
source=Path(sys.argv[1]);output=Path(sys.argv[2])
assert os.geteuid()==65534
value=np.frombuffer(source.read_bytes(),dtype=np.int64)
assert value.sum()==496
for path in (source,source.parent/'forbidden'):
    try:path.write_bytes(b'changed')
    except PermissionError:pass
    else:raise AssertionError('input mutation')
for family in (socket.AF_INET,socket.AF_INET6):
    try:socket.socket(family,socket.SOCK_STREAM)
    except PermissionError:pass
    else:raise AssertionError('network creation')
output.write_text(json.dumps(dict(sum=int(value.sum()),inputs_readonly=True,network_denied=True)))
"""

def main():
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                   task_name='teacher1337 single task four rank synthetic admission',
                   auto_connect_frameworks=False,auto_connect_arg_parser=False)
    assert os.environ['CLEARML_WORKER_ID']=='10.100.34.18-A100:gpu0,1,2,3'
    root=Path('/clearml_agent_cache')/('rbf1337-four-rank-'+task.id)
    root.mkdir(exist_ok=False)
    root.chmod(0o755)
    controls=root/'controls';controls.mkdir(mode=0o755)
    helper=controls/'restrict.py'
    helper.write_text(task.get_parameters()['General/restriction_source']);helper.chmod(0o444)
    gpu=controls/'gpu_probe.py';gpu.write_text(GPU_PROBE);gpu.chmod(0o444)
    verifier=controls/'verify.py';verifier.write_text(VERIFIER);verifier.chmod(0o444)
    import numpy as np
    source=controls/'fixture';source.write_bytes(np.arange(32,dtype=np.int64).tobytes());source.chmod(0o444)
    namespace_loader=controls/'rank_namespace.py'
    namespace_loader.write_text(task.get_parameters()['General/namespace_source'])
    namespace_loader.chmod(0o444)
    controls.chmod(0o555)
    def run_rank(rank):
        output=root/('rank-'+str(rank));output.mkdir(mode=0o755);os.chown(output,65534,65534)
        namespace=root/('namespace-'+str(rank))
        namespace.mkdir(mode=0o755)
        job=namespace/'job';job.mkdir(mode=0o755)
        sample=namespace/'sample';sample.mkdir(mode=0o755)
        (sample/'fixture').write_text(str(rank))
        (sample/'fixture').chmod(0o444)
        sample.chmod(0o555)
        mapped_output=namespace/'output';mapped_output.mkdir(mode=0o755)
        os.chown(mapped_output,65534,65534)
        smoke=job/'smoke.py'
        smoke.write_text("import ast\nsource=\"from pathlib import Path\\nvalue=Path('/sample/fixture').read_text()\\nPath('/output/result').write_text(value)\\n\"\nexec(compile(ast.parse(source), '<ordered0008-full-original>', 'exec'))\n")
        smoke.chmod(0o444);job.chmod(0o555)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),RBF_RANK=str(rank),
                 LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/nvidia/lib',
                 PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(output))
        device=subprocess.run([sys.executable,'-B',str(gpu)],env=env,cwd=output,capture_output=True,text=True)
        (root/('rank-'+str(rank)+'-gpu.log')).write_text(device.stdout+device.stderr)
        assert device.returncode==0,device.stderr
        device_proof=json.loads(device.stdout.strip().splitlines()[-1])
        verification=subprocess.run([sys.executable,'-B',str(helper),'--writable',str(output),'--writable','/dev/shm',
                 '--',sys.executable,'-B',str(verifier),str(source),str(output/'result.json')],
                 env=env,cwd=output,capture_output=True,text=True,close_fds=True)
        (root/('rank-'+str(rank)+'-verifier.log')).write_text(verification.stdout+verification.stderr)
        assert verification.returncode==0,verification.stderr
        restriction=json.loads(verification.stderr.splitlines()[0])['child_restrictions']
        assert restriction['landlock_abi']>=3 and restriction['after']['NoNewPrivs']=='1'
        assert restriction['non_UNIX_socket_creation_denied'] is True
        mapped=subprocess.run([sys.executable,'-B',str(helper),'--writable',str(mapped_output),'--writable','/dev/shm',
                '--',sys.executable,'-B',str(namespace_loader),'--namespace',str(namespace),
                '--source-root',str(job),'--generated-source-name','<ordered0008-full-original>','--receipt',str(mapped_output/'namespace-proof.json'),str(smoke)],
                env=env,cwd=mapped_output,capture_output=True,text=True,close_fds=True)
        assert mapped.returncode==0,mapped.stderr
        assert (mapped_output/'result').read_text()==str(rank)
        mapping_proof=json.loads((mapped_output/'namespace-proof.json').read_text())
        assert mapping_proof['compiled_sources'] and all(x['reverse_AST_equal'] for x in mapping_proof['compiled_sources'])
        raw=(output/'result.json').read_bytes()
        result=dict(rank=rank,gpu=device_proof,restrictions=restriction,namespace_proof=mapping_proof,
                    verification=json.loads(raw),external_result_SHA256=hashlib.sha256(raw).hexdigest())
        print(json.dumps(result),flush=True)
        return result
    report=dict(task_id=task.id,one_container=True,one_ClearML_task=True,docker_socket_used=False,
                synthetic_only=True,passed=False,ranks=[])
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(run_rank,i) for i in range(4)]
            errors=[]
            for future in concurrent.futures.as_completed(futures):
                try:report['ranks'].append(future.result())
                except Exception as error:errors.append(str(error))
        report['errors']=errors
        assert not errors,errors
        assert len({r['gpu']['uuid'] for r in report['ranks']})==4
        report['passed']=True
    finally:
        path=root/'report.json';path.write_text(json.dumps(report,indent=2))
        task.upload_artifact('four-rank-admission',artifact_object=str(path),wait_on_upload=True)
    task.close()

if __name__=='__main__':
    main()
