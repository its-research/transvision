"""Run and collect the source-locked native evaluator for cohorts staged on 216."""
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stage_metric_cohort import OUT,REMOTE,SSH
from read_native_metric_receipt import check,digest

PYTHON=REMOTE+'/interpreter/cpython-3.10.19-linux-x86_64-gnu/bin/python3.10'
ENV='env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONPATH='+REMOTE+'/modules '
WRAPPER=REMOTE+'/evaluate_v2v4real_native_vehicle.py'


def native_command(root,manifest_hash):
    return ENV+' '.join(map(shlex.quote,[PYTHON,WRAPPER,'--source',REMOTE,'--manifest',root+'/converted/manifest.json',
                                         '--manifest-sha256',manifest_hash,'--output',root+'/formal']))


def verify_fixture():
    fixture=REMOTE+'/fixture'
    code='import json,sys; d=json.load(open(sys.argv[1])); assert d["fixture"] is True and d["metrics"]==dict(AMOTA=.425,AMOTP=.425,sAMOTA=.425)'
    test='test -f '+fixture+'/formal/report.json || (cd '+fixture+' && '+ ENV+PYTHON+' '+WRAPPER+' --source '+REMOTE+' --manifest '+fixture+'/manifest.json --manifest-sha256 "$(sha256sum manifest.json | cut -d\' \' -f1)" --output '+fixture+'/formal > fixture.log 2>&1)'
    subprocess.run(SSH+[test],check=True)
    subprocess.run(SSH+[ENV+PYTHON+' -c '+shlex.quote(code)+' '+fixture+'/formal/report.json'],check=True)


def run(group,collect_only=False):
    folder=OUT/f'cohort{group}'
    while not (folder/'stage216.json').exists():
        time.sleep(5)
    stage=json.loads((folder/'stage216.json').read_bytes())
    base=REMOTE+f'/cohort{group}'
    assert stage['remote_directory']==base+'/converted'
    # A transient SSH disconnect leaves the user service and its original receipt on 216.
    service=f'rbf-native-metrics-cohort-{group}'
    cmd=native_command(base,stage['converted_manifest_sha256'])
    unit='systemd-run --user --unit='+service+' --property=Type=exec /bin/sh -c '+shlex.quote('exec '+cmd+' > '+base+'/metric.log 2>&1')
    if not collect_only:
        subprocess.run(SSH+['test -f '+base+'/formal/report.json || systemctl --user is-active --quiet '+service+' || '+unit],check=True)
        print('native service started',group,flush=True)
    while True:
        status=subprocess.run(SSH+['if test -f '+base+'/formal/report.json; then echo complete; else systemctl --user show -p ActiveState --value '+service+'; fi'],capture_output=True,text=True)
        if status.returncode==0:
            if status.stdout.strip()=='complete':
                break
            if status.stdout.strip() not in ('active','activating'):
                print('service unavailable; local recovery owns cohort',group,status.stdout.strip(),flush=True)
                return
        time.sleep(30)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        tmp=Path(tmp)
        with subprocess.Popen(SSH+['tar czf - -C '+base+' formal'],stdout=subprocess.PIPE) as download:
            with tarfile.open(mode='r|gz',fileobj=download.stdout) as archive:
                archive.extractall(tmp,filter='data')
            if download.wait()!=0:
                raise RuntimeError('native result transfer failed')
        candidate=tmp/'formal'
        canonical=folder/'formal'
        if not canonical.exists():
            try:
                candidate.rename(canonical)
            except OSError:
                if not (canonical/'report.json').exists():
                    raise
        if candidate.exists():
            a=json.loads((candidate/'report.json').read_bytes())
            b=json.loads((canonical/'report.json').read_bytes())
            if a['metrics']!=b['metrics']:
                candidate.rename(folder/'formal-216-discrepancy')
                raise ValueError(f'cross-host discrepancies in {group}')
            (folder/'duplicate-216-check.json').write_text(json.dumps(dict(metrics=a['metrics'],remote_sha256=digest(candidate/'report.json'),canonical_sha256=digest(canonical/'report.json')),indent=2)+'\n')
    check(folder)
    print('independently checked',group,flush=True)


if __name__=='__main__':
    collect_only=sys.argv[1:2]==['--collect-only']
    if not collect_only:
        verify_fixture()
    groups=map(int,sys.argv[2:] if collect_only else sys.argv[1:])
    with ThreadPoolExecutor(7) as pool:
        list(pool.map(lambda group:run(group,collect_only),groups))
