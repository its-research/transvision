"""Run three disjoint official-native evaluations using the bound portable runtime."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from clearml import Task

CASES=[(18,26),(27,35),(72,80)]
INPUT_TASK='__INPUT_TASK__'
PACKAGE_SHA='__PACKAGE_SHA__'
FIXTURE='__FIXTURE__'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',task_name='V2V native recovery',auto_connect_frameworks=False)
    root=Path(tempfile.mkdtemp(prefix='v2v-native-'+task.id+'-'))
    storage=Task.get_task(task_id=INPUT_TASK)
    from clearml import StorageManager
    from urllib.parse import urlsplit
    uri=urlsplit(storage.artifacts['verified-native-recovery-inputs'].url)
    assert uri.scheme=='http' and uri.netloc in {'10.100.35.118:8081','10.100.34.118:8081'}
    url=uri._replace(netloc='10.100.34.118:8081').geturl()
    packed=Path(StorageManager.get_local_copy(remote_url=url,extract_archive=False))
    assert digest(packed)==PACKAGE_SHA
    subprocess.run(['tar','xzf',str(packed),'-C',str(root)],check=True)
    py=root/'interpreter/cpython-3.10.19-linux-x86_64-gnu/bin/python3.10'
    env=dict(os.environ,PYTHONPATH=str(root/'modules'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             OMP_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    spec=json.loads((root/'inputs.json').read_bytes())
    fixture=root/'fixture'
    fixture.mkdir()
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(FIXTURE))) as tar:tar.extractall(fixture)
    def command(base,manifest_hash):
        return [str(py),str(root/'native.py'),'--source',str(root/'source'),'--output',str(base/'formal'),
                '--manifest',str(base/'converted/manifest.json'),'--manifest-sha256',manifest_hash]
    subprocess.run(command(fixture,digest(fixture/'converted/manifest.json')),env=env,stdout=subprocess.DEVNULL,check=True)
    smoke=json.loads((fixture/'formal/report.json').read_bytes())
    assert smoke['fixture'] and smoke['metrics']==dict(AMOTA=.425,AMOTP=.425,sAMOTA=.425)
    print('FIXED_NATIVE_CANARY_PASSED',flush=True)
    def run_case(case):
        first,last=case
        assert last-first==8 and first%9==0
        g=first//9
        base=root/f'cohort{g}'
        with (base/'native-output.log').open('w') as log:
            p=subprocess.Popen(command(base,spec[str(g)]['manifest']),env=env,stdout=log,stderr=subprocess.STDOUT)
            print('NATIVE_PROCESS_STARTED',g,p.pid,os.uname().nodename,flush=True)
            step=None
            while p.poll() is None:
                status=base/'formal/native.log'
                text=status.read_text() if status.exists() else ''
                thresholds=re.findall(r'confidence threshold [-.0-9]+, recall ([.0-9]+)',text)
                current=(status.exists(),len(thresholds),thresholds[-1:] or [])
                if step!=current:
                    print('COHORT_STEP',g,current,flush=True)
                    step=current
                time.sleep(20)
            if p.returncode:raise RuntimeError(f'native cohort {g} failed: {log.name}')
        report=json.loads((base/'formal/report.json').read_bytes())
        assert report['fixture'] is False and report['status']=='native_metrics_computed'
        assert all(digest(base/'formal'/name)==expected for name,expected in spec[str(g)]['native'].items())
        receipt=dict(group=g,task=task.id,remote_directory=str(base/'converted'),converted_manifest_sha256=spec[str(g)]['manifest'],
                     report_sha256=digest(base/'formal/report.json'),metrics=report['metrics'],package_sha256=PACKAGE_SHA)
        path=root/f'cohort{g}-report.tar.gz'
        with tarfile.open(path,'w:gz',compresslevel=2) as tar:tar.add(base/'formal',arcname='formal')
        assert task.upload_artifact(f'cohort{g}-native-files',path,wait_on_upload=True)
        small=root/f'cohort{g}-receipt.json'
        small.write_text(json.dumps(receipt,indent=2)+'\n')
        assert task.upload_artifact(f'cohort{g}-native-receipt',small,wait_on_upload=True)
        print('COHORT_REPORT',g,report['metrics'],flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run_case,CASES))
    task.close()


if __name__=='__main__':
    main()
