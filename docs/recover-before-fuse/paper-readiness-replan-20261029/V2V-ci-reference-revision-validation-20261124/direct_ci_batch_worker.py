"""Run up to four direct-production archive reviews on the current ClearML allocation."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from threading import Lock
from urllib.parse import urlsplit
import zipfile


def run_checker(task, args, work, key, publish):
    log = work/(key+'.log')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    with log.open('xb') as out:
        status = subprocess.run([sys.executable,'-Bu',*map(str,args)],env=env,cwd=work,stdout=out,stderr=subprocess.STDOUT).returncode
    if status:
        with publish:
            assert task.upload_artifact(key+'-log',log,wait_on_upload=True)
        raise RuntimeError(f'{key} exited {status}')


def qualify(task, root, rows, sample_sha, worker, publish):
    variants = {}
    for row in rows:
        pin = row['production_manifest_sha256']
        if pin in variants:
            continue
        key = 'qualify-'+pin[:12]
        out = root/(key+'.json')
        run_checker(task,[root/'direct_ci_case.py','--catalog-sha256',CATALOG_SHA,'--unit',row['unit'],'--qualify','--output',out],root,key,publish)
        variants[pin] = json.loads(out.read_bytes())
    record = dict(task=task.id,worker=worker,units=list(UNITS),catalog_sha256=CATALOG_SHA,package_sha256=PACKAGE_SHA,
                  sample_task=SAMPLE_TASK,sample_sha256=sample_sha,variants=variants)
    path = root/'direct-ci-worker-admission.json'
    path.write_text(json.dumps(record,allow_nan=False,sort_keys=True,indent=2)+'\n')
    assert task.upload_artifact('direct-ci-worker-admission',path,wait_on_upload=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_unit(task, root, row, worker, sample_sha, admission_sha, publish):
    unit = row['unit']
    with tempfile.TemporaryDirectory(prefix=f'unit{unit}-',dir=root) as working:
        work = Path(working)
        source = Task.get_task(task_id=row['producer'])
        assert source.id == row['producer']
        archive, db = work/'archive.tar.gz', work/'sequence-0.sqlite'
        checked_download(source,row['archive']['key'],row['archive'],archive)
        with tarfile.open(archive) as bundle:
            item = sqlite_member(bundle,row['database']['bytes'])
            with bundle.extractfile(item) as src, db.open('xb') as output:
                shutil.copyfileobj(src,output,1024**2)
        print('direct control archive extracted',unit,item.name,flush=True)
        result = work/'result.json'
        key = f'unit{unit}-direct-ci-review'
        run_checker(task,[root/'direct_ci_case.py','--catalog-sha256',CATALOG_SHA,'--unit',unit,'--database',db,'--output',result],work,key,publish)
        report = json.loads(result.read_bytes())
        assert report['unit']==unit and report['producer']==source.id and report['catalog_sha256']==CATALOG_SHA
        record = dict(task=task.id,worker=worker,unit=unit,member=item.name,catalog_sha256=CATALOG_SHA,
                      package_sha256=PACKAGE_SHA,admission_sha256=admission_sha,sample_task=SAMPLE_TASK,
                      sample_sha256=sample_sha,review=report)
        out = work/(key+'.json.gz')
        out.write_bytes(gzip.compress(json.dumps(record,allow_nan=False,sort_keys=True,separators=(',',':')).encode(),mtime=0))
        with publish:
            assert task.upload_artifact(key,out,wait_on_upload=True)
        print('direct control verified',unit,'trigger count',report['late_replay']['nonpositive_intermediates'],flush=True)


def main():
    assert __debug__ and sys.platform=='linux' and sys.version_info[:2]==(3,12)
    task = Task.init()
    worker = Task.get_task(task_id=task.id).data.last_worker
    assert worker in POOLS and 1 <= len(UNITS) <= 4 and len(os.sched_getaffinity(0)) >= len(UNITS)
    sample_sha = verify_predecessor()
    with tempfile.TemporaryDirectory(prefix='v2v-ci-direct-controls-',dir='/clearml_agent_cache') as directory:
        root = Path(directory)
        extract_package(root)
        raw = (root/'direct-ci-catalog.json').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == CATALOG_SHA
        catalog = json.loads(raw)
        assert list(UNITS) in catalog['batches']
        for name in RUNTIME_NAMES:
            source = root/('original-persistent-forest.py' if name.endswith('/persistent_forest.py') else 'frozen-runtime/'+name)
            destination = root/'original-runtime'/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            os.link(source,destination)
        by_unit = {r['unit']:r for r in catalog['units']}
        rows = [by_unit[u] for u in UNITS]
        assert shutil.disk_usage(root).free > sum(r['archive']['bytes']+r['database']['bytes'] for r in rows)+128*1024**2
        publish = Lock()
        admission_sha = qualify(task,root,rows,sample_sha,worker,publish)
        failures = {}
        print('starting independent direct controls',list(UNITS),worker,flush=True)
        with ThreadPoolExecutor(max_workers=len(rows)) as pool:
            jobs = {pool.submit(run_unit,task,root,row,worker,sample_sha,admission_sha,publish):row['unit'] for row in rows}
            for future in as_completed(jobs):
                u = jobs[future]
                try:
                    future.result()
                except Exception as exc:
                    failures[u] = f'{type(exc).__name__}: {exc}'
                    print('direct control incomplete',u,failures[u],flush=True)
        task.flush(wait_for_uploads=True)
        if failures:
            raise RuntimeError(str(failures))
    task.mark_completed()


if __name__=='__main__':
    main()

