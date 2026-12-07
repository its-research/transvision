"""Recover missing native reports from verified local cohorts during archive-host outages."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from read_native_metric_receipt import check,digest
from stage_metric_cohort import OUT

WRAPPER=Path(__file__).resolve().parents[4]/'tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py'
SOURCE=OUT.parent/'artifacts/v2v4real-native-vehicle-coordinate-evaluator-code-v1-20261005/fixed-native-reference'
PYTHON=OUT.parent/'runtimes/native-DMSTrack-evaluator-historical-versions-20261011/bin/python'


def recover(group):
    d=OUT/f'cohort{group}'
    target=d/'formal'
    report=target/'report.json'
    completed=d/'independent-metrics.json'
    if completed.exists():
        return
    c=json.loads((d/'independent-conversion.json').read_bytes())
    assert digest(d/'converted/manifest.json')==c['converted_manifest_sha256']
    backup=d/'formal-local-recovery'
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONUNBUFFERED='1')
    if not (backup/'report.json').exists():
        cmd=[str(PYTHON),str(WRAPPER),'--manifest',str(d/'converted/manifest.json'),'--manifest-sha256',c['converted_manifest_sha256'],
             '--source',str(SOURCE),'--output',str(backup)]
        with (d/'local-recovery.log').open('a') as log:
            job=subprocess.Popen(cmd,start_new_session=True,env=env,stdout=log,stderr=subprocess.STDOUT)
            print('started local recovery',group,job.pid,flush=True)
            while job.poll() is None:
                if completed.exists() and report.exists():
                    os.killpg(job.pid,signal.SIGTERM)
                    job.wait()
                    print('authoritative report already collected',group,flush=True)
                    return
                time.sleep(15)
            if job.returncode:
                raise RuntimeError(f'local evaluation {group}: {job.returncode}')
    if not target.exists():
        try:
            backup.rename(target)
        except OSError:
            if not report.is_file():
                raise
    if (backup/'report.json').exists():
        left=json.loads((backup/'report.json').read_bytes())['metrics']
        right=json.loads(report.read_bytes())['metrics']
        if left!=right:
            raise ValueError(f'cross-host discrepancy in cohort {group}: {left} versus {right}')
    check(d)
    print('verified local recovery',group,flush=True)


if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(recover,map(int,sys.argv[1:])))
