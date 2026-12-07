"""One bounded, synthetic-only Linux composition check; no real inputs."""
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import qualify_explicit_index_linux_ssh112 as baseline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REMOTE = '/home/lbin/rbf-explicit-index-storage-entry-controls-20261015'


def programs():
    job, supervisor, deploy = baseline.programs()
    old = 'check_indexed_archive_from_binding_candidate.Controls'
    assert job.count(old) == 1
    job = job.replace(old, 'check_explicit_index_storage_entry_candidate.Controls')
    job = job.replace('original four-hour storage qualification wall reached',
                      'synthetic 240-second software wall reached')
    job = job.replace("'scope':'explicit full-index synthetic controls only; no real archive or teacher numerical acceptance'",
                      "'scope':'explicit index plus full storage pipeline synthetic controls only; no real data or numerical teacher acceptance'")
    anchor = "raw=json.dumps(record,indent=2).encode();(out/'controls.json').write_bytes(raw)"
    assert job.count(anchor) == 1
    job = job.replace(anchor, "record['output_tree_bytes']=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())\nassert record['output_tree_bytes']<64*1024**2\n" + anchor)
    for name, code in [('job', job), ('supervisor', supervisor), ('deploy', deploy)]:
        compile(code, name, 'exec')
    return job, supervisor, deploy


def main():
    receipt = HERE / 'explicit-index-storage-entry-linux-launch-20261015.json'
    assert not receipt.exists(), 'preserve prior attempt'
    job, supervisor, deploy = programs()
    contract = json.loads((HERE / 'real-virtual-storage-contract-20261015.json').read_bytes())
    contract['scope'] = 'synthetic storage composition only; no experiment inputs or model references mounted'
    contract['resource_contract'].update(
        CPU_affinity=[2], wall_seconds=300, max_compact_bytes=4*1024**2,
        max_output_representations_bytes=64*1024**2,
        # Existing virtual storage reserves16GiB, numeric reserves2GiB,
        # and other allocations reserve6GiB, plus the inherited8GiB floor.
        other_reserved_bytes=24*1024**3)
    paths = [HERE / name for name in (
        'check_explicit_index_storage_entry_candidate.py',
        'run_virtual_teacher_storage_explicit_index_candidate.py',
        'indexed_archive_from_binding_candidate.py')]
    files = {str(path.relative_to(ROOT)): path.read_bytes() for path in paths}
    files.update({'job.py': job.encode(), 'supervisor.py': supervisor.encode()})
    assert sum(map(len, files.values())) < 64*1024
    pins = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    payload = {'root': REMOTE, 'code_root': baseline.real.CODE_ROOT,
               'contract': contract, 'source_pins': pins,
               'request': {'source_pins': pins},
               'files': {name: {'data': base64.b64encode(raw).decode(), 'sha256': pins[name]}
                         for name, raw in files.items()}}
    run = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                          'lbin@10.100.35.112', 'python3 -u -c ' + shlex.quote(deploy)],
                         input=json.dumps(payload), capture_output=True, text=True, timeout=30)
    record = {'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr,
              'source_pins': pins, 'remote_root': REMOTE,
              'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'real_data_mounted': False, 'scientific_acceptance': False,
              'real_large_database_qualified': False}
    with receipt.open('x') as out:
        json.dump(record, out, indent=2)
    print(json.dumps(record))
    if run.returncode:
        raise SystemExit(run.returncode)


if __name__ == '__main__':
    main()
