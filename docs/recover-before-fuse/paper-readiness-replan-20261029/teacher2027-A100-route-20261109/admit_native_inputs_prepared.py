"""Prepared teacher2027 native storage and input admission; no production."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET

os.environ['CLEARML_CACHE_DIR'] = '/clearml_agent_cache/rbf-teacher2027-native-admission-cache-once-20261109'
from clearml import Task

FILES = 'http://10.100.34.118:8081'
MAIN = 'bb9fb313fca94978973795cb3fd327e0'
PUBLICATION = 'b21ba0a19f36467f86ee7f481835bd63'
REFERENCE_SHA = 'a2a0770abc5e0d459b76f6f4851623bec2ce3c719a560a93f880f86977d9a69e'
BOOTSTRAP_SHA = 'ec7a9f244e9ca88a8c08032548f1762a21f2b054d548b4b2c8ae41569217ef57'
# Empirical baseline, not a mathematical upper bound for a different seed.
BASE_RAW = 564334962396
BASE_ARCHIVES = 467094525944
OUTPUT_FACTOR = 4
INPUT_RESERVE = 64 * 1024**3
FAILURE_RESERVE = 512 * 1024**3


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def native_mount(path):
    resolved = path.resolve()
    rows = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left, right = line.split(' - ', 1)
        a, b = left.split(), right.split()
        point = Path(a[4].replace('\\040', ' '))
        if resolved == point or resolved.is_relative_to(point):
            rows.append((len(point.parts), str(point), b[0], a[5]))
    row = max(rows)
    assert row[2] in ('xfs', 'ext4', 'btrfs') and 'rw' in row[3].split(',')
    return dict(path=str(resolved), mountpoint=row[1], filesystem=row[2], options=row[3])


def fetch(spec, target):
    source = Task.get_task(task_id=spec['task'])
    a = source.artifacts[spec['key']]
    identity = (a.url, a.size, a.hash)
    assert a.size == spec['bytes'] and a.hash == spec['sha256']
    assert a.url.startswith(FILES + '/')
    local = a.get_local_copy(extract_archive=False)
    assert local is not None
    local = Path(local)
    assert local.stat().st_size == a.size and digest(local) == a.hash
    with local.open('rb') as f, target.open('xb') as out:
        shutil.copyfileobj(f, out, 4*1024**2)
        out.flush()
        os.fsync(out.fileno())
    assert target.stat().st_size == a.size and digest(target) == a.hash
    source.reload()
    a = source.artifacts[spec['key']]
    assert (a.url, a.size, a.hash) == identity
    return dict(bytes=a.size, sha256=a.hash, full_SHA_readback=True)


def main():
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                     task_name='teacher2027 native storage and frozen input admission',
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False, output_uri=FILES)
    report = dict(task_id=task.id, at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  worker=os.environ.get('CLEARML_WORKER_ID'), production_started=False,
                  model_forward_executed=False, complete_production_capacity_proven=False,
                  automatic_retry=False)
    error = None
    try:
        assert report['worker'] == '10.100.34.18-A100:gpu4,5,6,7'
        root = Path('/clearml_agent_cache')
        report['mount'] = native_mount(root)
        root = root / ('rbf-teacher2027-admission-' + task.id)
        root.mkdir()
        report['retained_directory'] = str(root)
        report['download_cache_directory'] = os.environ['CLEARML_CACHE_DIR']
        free = shutil.disk_usage(root).free
        required = OUTPUT_FACTOR*(BASE_RAW+BASE_ARCHIVES)+INPUT_RESERVE+FAILURE_RESERVE
        report['capacity'] = dict(free_bytes=free, proposed_required_bytes=required,
            baseline_raw_bytes=BASE_RAW, baseline_archive_bytes=BASE_ARCHIVES,
            empirical_multiplier=OUTPUT_FACTOR, input_reserve=INPUT_RESERVE,
            failure_reserve=FAILURE_RESERVE, mathematical_upper_bound=False)
        assert free >= required
        sentinel = root/'write-readback-check'
        token = ('teacher2027:' + task.id).encode()
        with sentinel.open('xb') as f:
            f.write(token); f.flush(); os.fsync(f.fileno())
        assert sentinel.read_bytes() == token
        q = subprocess.run(['nvidia-smi','-q','-x'],capture_output=True,text=True,check=True)
        rows = [[g.findtext('uuid'),g.findtext('minor_number'),g.findtext('product_name')]
                for g in ET.fromstring(q.stdout).findall('gpu')]
        assert len(rows) == 4 and {int(row[1]) for row in rows} == {4,5,6,7}
        assert len({row[0] for row in rows}) == 4 and all('A100' in row[2] for row in rows)
        q = subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                            '--format=csv,noheader'],capture_output=True,text=True,check=True)
        visible = {row[0] for row in rows}
        assert not [line for line in q.stdout.splitlines() if line.split(',')[0].strip() in visible]
        report['gpus'] = rows
        main_task = Task.get_task(task_id=MAIN)
        assert str(main_task.status) == 'completed'
        params = main_task.get_parameters(); plan = json.loads(params['General/plan'])
        canonical = json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert hashlib.sha256(canonical).hexdigest() == params['General/recipe_sha256']
        assert plan['seed'] == 2027
        assets = {k:plan[k] for k in ('source','events','checkpoint','weights_archive','cache_archive','cache_manifest')}
        assets.update({'forward-%d'%i:v for i,v in enumerate(plan['forward_outputs'])})
        assert len(assets)==10 and sum(v['bytes'] for v in assets.values())==3101741771
        assets.update(reference=dict(task=PUBLICATION,key='teacher2027-current-main-reference',bytes=5617,sha256=REFERENCE_SHA),
                      bootstrap=dict(task=PUBLICATION,key='teacher2027-current-main-bootstrap-candidate',bytes=64925,sha256=BOOTSTRAP_SHA))
        report['inputs'] = {}
        for key, spec in assets.items():
            assert shutil.disk_usage(root).free >= required
            report['inputs'][key] = fetch(spec, root/key)
            print(json.dumps(dict(stage='input_full_SHA_readback',key=key,**report['inputs'][key])),flush=True)
        report['all_twelve_assets_SHA_passed'] = True
        report['native_path_write_readback_passed'] = True
        report['empirical_capacity_threshold_passed'] = True
        report['runtime_model_and_full_production_admission'] = False
    except BaseException as exc:
        error = exc
        report.update(error_type=type(exc).__name__,error=str(exc),admission_failed=True)
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/'native-input-admission.json'
        p.write_text(json.dumps(report,indent=2))
        assert task.upload_artifact('native-input-admission',artifact_object=str(p),wait_on_upload=True,retries=0)
    if error is not None:
        raise error
    task.close()


if __name__ == '__main__':
    main()
