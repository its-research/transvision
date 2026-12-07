"""Retrieve database-bound prediction columns through the internal archive host."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
import sys
import tempfile
from export_cohort_predictions import locate, ROOT, SSH, OUT

remote='/mnt/data/recover-before-fuse/V2V-nine-cohort-export'


def fetch(unit):
    c,art,row=locate(unit)
    job=dict(unit=unit,uri=art['uri'],auth=c.authorization,archive=art['hash'],
             database=row['database_sha256'],events=row['events'])
    proc=subprocess.run(SSH+['python3 '+remote+'/project.py'],input=json.dumps(job).encode(),stdout=subprocess.PIPE,check=True)
    proof=json.loads(proc.stdout)
    with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as target:
        subprocess.run(SSH+['cat '+remote+f'/unit{unit}.jsonl.gz'],stdout=target,check=True)
    from pathlib import Path
    path=Path(target.name)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==proof['output'] and proof['database']==row['database_sha256']
    path.replace(OUT/f'unit{unit}.jsonl.gz')
    (OUT/f'unit{unit}-export.json').write_text(json.dumps(proof,indent=2)+'\n')
    print('retrieved',unit,proof['events'],proof['objects'],flush=True)


if __name__=='__main__':
    subprocess.run(SSH+['mkdir -p '+remote+' && cat > '+remote+'/project.py'],
                   input=(ROOT/'project_archive_predictions.py').read_bytes(),check=True)
    with ThreadPoolExecutor(4) as pool:
        for _ in pool.map(fetch,map(int,sys.argv[1:])):
            pass
