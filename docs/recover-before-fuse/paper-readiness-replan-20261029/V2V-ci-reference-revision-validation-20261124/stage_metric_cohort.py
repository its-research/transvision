"""Stage only independently converted native inputs for the batch on host 216."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from join_216_stage import SSH
from read_native_metric_receipt import digest

OUT=Path('/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation')
REMOTE='/mnt/data/recover-before-fuse/V2V-nine-cohort-export/metric-node'
FILES=('manifest.json','conversion-receipt.json','ground_truth.jsonl','predictions.jsonl')


def stage(group):
    folder=OUT/f'cohort{group}'
    ready=folder/'independent-conversion.json'
    while not ready.exists():
        time.sleep(5)
    report=json.loads(ready.read_bytes())
    assert digest(folder/'converted/manifest.json')==report['converted_manifest_sha256']
    dest=REMOTE+f'/cohort{group}/converted'
    args=SSH+[f'mkdir -p {dest} && tar xzf - -C {dest}']
    with subprocess.Popen(args,stdin=subprocess.PIPE) as upload:
        with tarfile.open(fileobj=upload.stdin,mode='w|gz',compresslevel=2) as tar:
            for name in FILES:
                tar.add(folder/'converted'/name,arcname=name)
        upload.stdin.close()
        if upload.wait()!=0:
            raise RuntimeError('216 upload failed')
    sums=''.join(f'{digest(folder/"converted"/f)}  {f}\n' for f in FILES)
    subprocess.run(SSH+[f'cd {dest} && sha256sum -c -'],input=sums.encode(),check=True,stdout=subprocess.DEVNULL)
    (folder/'stage216.json').write_text(json.dumps(dict(converted_manifest_sha256=report['converted_manifest_sha256'],remote_directory=dest))+'\n')
    print('staged',group,flush=True)


if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(stage,map(int,sys.argv[1:])))
