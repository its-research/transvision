"""Prepared one-shot Linux software/resource check; no scientific inputs opened."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

FILES = None
WORKER = 'ubuntu26-2:gpu4,5,6,7'
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'


def main():
    if sys.platform != 'linux' or not __debug__:
        raise RuntimeError('Linux only; no Mac computation')
    from clearml import Task
    from clearml.backend_api.session import Session
    import requests
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
        task_name='teacher2027 dynamic four slots pool2 software admission once 20261129',
        reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,
        output_uri='http://10.100.34.118:8081')
    task.reload()
    assert task.id == os.environ['CLEARML_TASK_ID'] and task.data.last_worker == WORKER
    assert task.data.to_dict()['container']['image'] == IMAGE
    source = Path(__file__).read_bytes()
    assert source == task.data.script.diff.encode()
    cache=Path('/clearml_agent_cache')
    assert cache.resolve(strict=True)==cache
    root=Path(tempfile.mkdtemp(prefix='teacher2027-dynamic-pool2-software-',dir=cache))
    report=dict(task=task.id,worker=WORKER,started=datetime.now(timezone.utc).isoformat(),
        entry_sha256=hashlib.sha256(source).hexdigest(),software_passed=False,
        scientific_inputs_opened=False,real_oracle_imported=False,numerical_started=False,
        real_schema_qualified=False,real_peak_memory_qualified=False,automatic_retry=False)
    try:
        pins={}
        for name,raw in FILES.items():
            assert Path(name).name==name
            body=raw.encode()
            (root/name).write_bytes(body)
            pins[name]=hashlib.sha256(body).hexdigest()
            if name.endswith('.py'):
                compile(raw,name,'exec',optimize=0)
        report['sources']=pins
        sys.path.insert(0,str(root))
        from quartet import observed_resources
        report['resources']=observed_resources()
        report['native_free_bytes']=__import__('shutil').disk_usage(root).free
        gpu=subprocess.run(['nvidia-smi','--query-gpu=uuid,index,memory.total,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        processes=subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        report['gpu_inventory']=gpu.stdout.splitlines()
        report['gpu_compute_processes']=processes.stdout.splitlines()
        # Twelve is a conservative demand: four parents plus eight candidate
        # children. It is NOT a new CPU/affinity limit or inferred effective usage.
        report['visible_cpu_meets_conservative_12']=report['resources']['effective_logical_cpus'] >= 12
        from parallel_sequence import PINS
        for name,expected in PINS.items():
            assert pins[name+'.py']==expected, name
        assert pins['frozen_trajectory.txt']=='37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
        from ordered_teacher_trajectory_adapter import overlay_function,restore_function,shape
        original,=[n for n in ast.parse(FILES['frozen_trajectory.txt']).body
                   if isinstance(n,ast.FunctionDef) and n.name=='verify_database']
        assert shape(restore_function(overlay_function(original)))==shape(original)
        report['actual_frozen_parent_ast_roundtrip']=True
        from build_parallel_numeric import render
        numeric=render(FILES['frozen_numeric.txt'].encode(),FILES['frozen_context.txt'].encode())
        (root/'numeric_parallel2.py').write_text(numeric)
        report['built_numeric_sha256']=hashlib.sha256(numeric.encode()).hexdigest()
        log=root/'synthetic.log'
        with log.open('xb') as stream:
            result=subprocess.run([sys.executable,'-Bu',str(root/'check_dynamic_pool2.py'),'-v'],
                cwd=root,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=False)
        report['test_exit_code']=result.returncode
        report['test_log_sha256']=hashlib.sha256(log.read_bytes()).hexdigest()
        print(log.read_text(),flush=True)
        result.check_returncode()
        report['software_passed']=True
    finally:
        report['finished']=datetime.now(timezone.utc).isoformat()
        path=root/'software-report.json'
        path.write_text(json.dumps(report,indent=2,allow_nan=False))
        assert task.upload_artifact('software-report',path,wait_on_upload=True,retries=0)
        if (root/'synthetic.log').is_file():
            assert task.upload_artifact('synthetic-log',root/'synthetic.log',wait_on_upload=True,retries=0)
        task.flush(wait_for_uploads=True)
        task.reload()
        artifact=task.artifacts['software-report']
        local=path.read_bytes()
        assert artifact.size==len(local) and artifact.hash==hashlib.sha256(local).hexdigest()
        from urllib.parse import urlsplit,urlunsplit
        url=urlsplit(artifact.url)
        assert url.scheme=='http' and url.netloc in ('10.100.34.118:8081','10.100.35.118:8081')
        assert not url.query and not url.fragment
        address=urlunsplit(('http','10.100.34.118:8081',url.path,'',''))
        with requests.get(address,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                          stream=True,allow_redirects=False,timeout=(15,60)) as response:
            assert response.status_code==200
            body=bytearray()
            for block in response.iter_content(65536):
                body.extend(block)
                assert len(body)<=len(local)
        assert bytes(body)==local and hashlib.sha256(body).hexdigest()==artifact.hash
        print(json.dumps(dict(software_report_full_SHA_readback=True,report_sha256=artifact.hash,
              report_bytes=len(local),software_passed=report['software_passed'],
              numerical_started=False,real_schema_qualified=False,real_peak_memory_qualified=False)),flush=True)
    task.close()


if __name__=='__main__': main()
