"""Guarded Linux synthetic entry controls; no real teacher input or retry."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import launch_random_read_profile_linux_ssh112 as baseline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def payload():
    value = baseline.payload()
    value['root'] = '/home/lbin/rbf-unbuffered-storage-entry-controls-v2-20261015'
    value['contract']['scope'] = 'synthetic full storage entry controls; no real SQLite or model data'
    files = {name: base64.b64decode(spec['data']) for name, spec in value['files'].items()}
    old_profile = str((HERE/'profile_random_gzip_reads_candidate.py').relative_to(ROOT))
    del files[old_profile]
    job = files['job.py'].decode()
    anchor = 'from profile_random_gzip_reads_candidate import profile'
    assert job.count(anchor) == 1
    job = job.replace(anchor, "(out/'tmp').mkdir();os.environ['TMPDIR']='/output/tmp'\nfrom check_unbuffered_storage_entry_candidate import run_controls as profile")
    compile(job, 'guarded_full_entry_controls', 'exec')
    files['job.py'] = job.encode()
    for name in ('check_unbuffered_storage_entry_candidate.py',
                 'run_virtual_teacher_storage_unbuffered_candidate.py'):
        path = HERE/name
        files[str(path.relative_to(ROOT))] = path.read_bytes()
    value['source_pins'] = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    value['files'] = {name: {'data': base64.b64encode(raw).decode(),
                            'sha256': value['source_pins'][name]} for name, raw in files.items()}
    return value


if __name__ == '__main__':
    out = HERE/'unbuffered-storage-entry-linux-launch-v2-20261015.json'
    assert not out.exists(), 'preserve prior controls'
    value = payload()
    run = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
        'lbin@10.100.35.112', 'python3 -u -c '+shlex.quote(baseline.DEPLOY)],
        input=json.dumps(value), capture_output=True, text=True, timeout=30)
    record = {'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr,
              'source_pins': value['source_pins'], 'real_inputs_mounted': False,
              'scientific_acceptance': False}
    with out.open('x') as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps(record))
    if run.returncode:
        raise SystemExit(run.returncode)
