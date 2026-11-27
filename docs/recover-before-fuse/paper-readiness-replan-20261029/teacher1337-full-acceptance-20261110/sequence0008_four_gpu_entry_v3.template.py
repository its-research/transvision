"""Original0008 six checks on ClearML, with source-bound ordered scheduling.

The controller must first close index24. Input/source code stays byte-identical;
the isolated numerical child is the sole scientific execution, once only.
"""
from pathlib import Path
import base64
import datetime
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import xml.etree.ElementTree as ET

SOURCES = __SOURCES_JSON__
PROFILE = __PROFILE_JSON__
DEST = 'http://10.100.34.118:8081'
R = Path('/Volumes/Data/test/recover-before-fuse')
RESERVE = 8 * 1024**3
UPPER = 2210723914
DECODED = 1911611392
STAGE = 578150347
CONTRACT = '1a02c2b942c6b722b0376fb2b0d1552691ae94c85434f655d4d4b80179fe8c46'
MANIFEST = '3d60a6ea32b8c5ec771fa080d8a6a5f2da53c10e2867a959e18e74bf9f3de685'
OPTIMIZED = '819cc9b86108e2e3e0c16935d3dcf4d1960a8792e6a8db44351769ab562d59ba'
ASSETS = [
    dict(task='49fcf6f38b0b4377a11992d7efcd3a7f', key='teacher1337-common-supplement',
         size=139192320, sha='1a8b4760929762f62391358776f35d0caa9999d355c4fa3664b0992d8c40dd45', host='10.100.34.118:8081'),
    dict(task='5a76cc027970456f8e3b025dbc6d0e9b', key='cache-v2',
         size=3175128610, sha='43dc864cad46f4b85679ba9cb99e3da77321efeafe5bbbae17c2bd3d255f8a81', host='10.100.35.118:8081'),
    dict(task='c024d252b1924e17b77a04c8c9d1d2b8', key='original0008-payload',
         size=578181120, sha='ef843977951f8b10ea8441b51186261a77ac99585b8acfb6ab3a788bfbf72e7e', host='10.100.34.118:8081'),
    dict(task='c024d252b1924e17b77a04c8c9d1d2b8', key='optimized0008-overlay',
         size=61440, sha='1c3ca5085647500737a594aaf0b7cfc771509a9b006fc33f0094a0df6a9d29a1', host='10.100.34.118:8081')]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def ordinary(path, file=False):
    path = Path(path).absolute()
    assert path.exists() and not any(p.is_symlink() for p in (path, *path.parents)), str(path)
    if file:
        assert path.is_file()
    return path


def module(name, path, expected):
    assert sha(ordinary(path, True)) == expected
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


def mount(path):
    path = ordinary(path)
    matches = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left, right = line.split(' - ', 1)
        a, b = left.split(), right.split()
        location = Path(a[4].replace('\\040', ' '))
        if path == location or path.is_relative_to(location):
            matches.append(dict(mountpoint=str(location), root=a[3].replace('\\040', ' '),
                                filesystem=b[0], device=a[2], options=a[5]))
    return max(matches, key=lambda x:len(Path(x['mountpoint']).parts))


def resources(worker, task_id):
    assert platform.machine() == 'x86_64' and platform.python_version() == '3.12.3'
    from importlib.metadata import version
    versions = {name:version(name) for name in ['numpy','scipy','torch','clearml']}
    assert versions == dict(numpy='1.26.4', scipy='1.14.1', torch='2.6.0', clearml='2.1.5')
    assert worker in PROFILE['workers'] and os.geteuid() == 0
    tree = ET.fromstring(command(['nvidia-smi','-q','-x']))
    rows = [dict(uuid=g.findtext('uuid'), minor=int(g.findtext('minor_number')),
                 name=g.findtext('product_name')) for g in tree.findall('gpu')]
    busy = set(command(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader']).splitlines())
    assert len(rows) == len({r['uuid'] for r in rows}) == 4
    assert {r['minor'] for r in rows} == set(PROFILE['workers'][worker])
    assert all(PROFILE['GPU_name_contains'] in r['name'] for r in rows)
    assert not busy.intersection(r['uuid'] for r in rows)
    cache = ordinary('/clearml_agent_cache')
    output = ordinary('/output')
    alias = ordinary(cache / ('rbf1337-0008-output-' + task_id))
    assert (output.stat().st_dev, output.stat().st_ino) == (alias.stat().st_dev, alias.stat().st_ino)
    assert not list(output.iterdir()), 'Only a fresh task-owned output directory is allowed'
    assert mount(output)['filesystem'] in ('ext4','xfs','btrfs')
    assert mount(cache)['filesystem'] in ('ext4','xfs','btrfs')
    assert cache.stat().st_dev == output.stat().st_dev
    # Retain source packages and a complete archive even if decoded scratch is
    # preserved after failure. No numerical output is trimmed to fit a budget.
    native_required = sum(a['size'] for a in ASSETS) + 2*DECODED + 4*UPPER + 2*1024**3 + RESERVE
    # Shared namespace, original job, logical hard links, and small controls.
    root_required = 3391708667 + STAGE + 139056929 + 64*1024**2 + RESERVE
    required = {}
    for path, amount in [(cache,native_required), (Path('/'),root_required)]:
        dev = path.stat().st_dev
        required[dev] = required.get(dev, 0) + amount
    for path in (cache, Path('/')):
        assert shutil.disk_usage(path).free > required[path.stat().st_dev]
    mem = {k:int(v.split()[0])*1024 for k,v in
           (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
    assert mem['MemAvailable'] > RESERVE
    for path in [R,Path('/inputs'),Path('/sample'),Path('/job'),Path('/runtime'),Path('/factor-source'),Path('/reference')]:
        assert not path.exists() and not any(p.is_symlink() for p in (path,*path.parents))
    return dict(gpus=rows, versions=versions, kernel=platform.release(),
                native_mount=mount(cache), output_mount=mount(output),
                native_free_bytes=shutil.disk_usage(cache).free,
                root_free_bytes=shutil.disk_usage('/').free, required_free_bytes_by_device=required,
                MemAvailable_observed=mem['MemAvailable'], affinity_observed=sorted(os.sched_getaffinity(0)),
                cpu_max_observed=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
                memory_max_observed=Path('/sys/fs/cgroup/memory.max').read_text().strip(),
                ancestor_cgroup_limits_not_proven=True, new_CPU_RAM_BLAS_affinity_or_CUDA_limits=False,
                physical_four_card_group_idle=True, output_is_task_owned_native_persistent_directory=True)


def hardlink_tree(source, target):
    assert source.is_dir() and not target.exists()
    target.mkdir(parents=True, mode=0o755)
    for path in sorted(source.rglob('*')):
        ordinary(path)
        dest = target / path.relative_to(source)
        if path.is_dir():
            dest.mkdir(mode=0o755)
        else:
            assert path.is_file()
            os.link(path, dest)
            assert (path.stat().st_dev,path.stat().st_ino) == (dest.stat().st_dev,dest.stat().st_ino)


def freeze_inputs(roots):
    files = 0
    for root in roots:
        for path in [root,*sorted(root.rglob('*'))]:
            ordinary(path)
            assert path.stat().st_uid == 0
            path.chmod(0o555 if path.is_dir() else 0o444)
            assert path.stat().st_mode & 0o222 == 0
            if path.is_file():
                files += 1
    return files


def restricted_run(controls, argv, name):
    helper = controls / 'restrict_numerical_child.py'
    assert sha(helper) == SOURCES[helper.name]['sha256']
    target = Path('/output')
    began = time.monotonic()
    with (target / (name+'.stdout.log')).open('xb') as stdout, (target / (name+'.stderr.log')).open('xb') as stderr:
        result = subprocess.run([sys.executable,'-B',str(helper),'--writable','/output','--writable','/dev/shm',
             '--',sys.executable,'-B',*argv],stdout=stdout,stderr=stderr,close_fds=True,
             env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TMPDIR='/output/tmp'))
    with (target / (name+'.stderr.log')).open('r') as stream:
        first = stream.readline(16385)
    restriction = None
    parse_error = None
    try:
        assert len(first) <= 16384
        restriction = json.loads(first)['child_restrictions']
    except (ValueError,KeyError,AssertionError) as exc:
        parse_error = dict(error_type=type(exc).__name__,error=str(exc))
    record = dict(stage=name, actual_child_exit_code=result.returncode, restrictions=restriction,
                  restrictions_parse_error=parse_error,
                  monotonic_wall_seconds=time.monotonic()-began, automatic_retry=False,
                  stdout_SHA256=sha(target/(name+'.stdout.log')), stderr_SHA256=sha(target/(name+'.stderr.log')))
    save(target/(name+'-terminal.json'),record)
    assert result.returncode == 0, name + ' child failed; preserve without retry'
    assert parse_error is None
    assert restriction['landlock_abi'] >= 3 and restriction['after']['NoNewPrivs'] == '1'
    assert restriction['after']['Seccomp'] == '2'
    assert all(int(restriction['after'][k],16) == 0 for k in ('CapInh','CapPrm','CapEff','CapAmb'))
    return record


def source_seven(shared, verifier, source):
    from clearml import Task
    from clearml.backend_api.session import Session
    from urllib.parse import urlsplit
    import requests
    task = Task.get_task(task_id=source['original_source_Task'])
    task.reload()
    assert str(task.status) == 'completed'
    artifact = task.artifacts[source['archive_key']]
    assert artifact.size == source['archive_bytes'] and artifact.hash == source['archive_SHA256']
    url = urlsplit(artifact.url)
    assert url.scheme == 'http' and url.netloc == '10.100.34.118:8081'
    def progress(value):
        print(json.dumps(dict(source7_progress=value)),flush=True)
    with requests.get(artifact.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                      stream=True,allow_redirects=False,timeout=(15,180)) as response:
        assert response.status_code == 200 and response.headers.get('Content-Encoding','identity') == 'identity'
        response.raw.decode_content = False
        proof = verifier.verify(response.raw,artifact.size,artifact.hash,source['original_seven_files'],progress)
    task.reload()
    assert task.artifacts[source['archive_key']].size == artifact.size
    assert task.artifacts[source['archive_key']].hash == artifact.hash
    proof.update(sequence='0008', source_task=task.id, artifact_key=source['archive_key'],
                 source_location='current_registered_original_ClearML_archive',
                 source_payload_locality_not_inherited=True, Mac_current_files_SHA_checked=False,
                 Mac_SHA_or_numeric_computation=False)
    save(Path('/output/source7-current-registered-archive.json'),proof)
    return proof


def archive_output(base, output):
    paths = [ordinary(p,True) for p in sorted(output.rglob('*')) if p.is_file()]
    before = {p.relative_to(output).as_posix():(p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns) for p in paths}
    assert shutil.disk_usage(base).free > sum(s[2] for s in before.values()) + RESERVE + 32*1024**2
    pins = {p.relative_to(output).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in paths}
    destination = base / 'complete-output.tar'
    with destination.open('xb') as stream:
        with tarfile.open(fileobj=stream,mode='w',format=tarfile.USTAR_FORMAT) as tar:
            for path in paths:
                name = path.relative_to(output).as_posix()
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
                info = tarfile.TarInfo(name)
                info.size = pins[name]['bytes']
                info.mode = 0o444
                with path.open('rb') as source:
                    tar.addfile(info,source)
        stream.flush()
        os.fsync(stream.fileno())
    after = {p.relative_to(output).as_posix():(p.stat().st_dev,p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ctime_ns) for p in paths}
    assert before == after
    for path in paths:
        assert sha(path) == pins[path.relative_to(output).as_posix()]['sha256']
    manifest = dict(archive_bytes=destination.stat().st_size, archive_SHA256=sha(destination),
                    members=pins, all_outputs_preserved=True, partial_outputs_or_failed_scratch_not_deleted=True,
                    independent_registered_readback_still_required=True)
    file = base / 'complete-output-manifest.json'
    save(file,manifest)
    return destination,file


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    from clearml import Task
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                    task_name='teacher1337 original0008 four-card isolated full verification once 20261110',
                    reuse_last_task_id=False,auto_connect_frameworks=False,auto_connect_arg_parser=False,output_uri=DEST)
    params = task.get_parameters()
    plan = json.loads(params['General/plan'])
    assert hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest() == params['General/plan_SHA256']
    assert plan['sequence'] == '0008' and plan['seed'] == 1337 and plan['automatic_retry'] is False
    assert plan['real_index24_external_closure_verified_on112'] is True
    assert plan['prior_index24']['qualified_sequences'] == 24
    assert plan['source_binding']['manifest_SHA256'] == MANIFEST and plan['source_binding']['contract_SHA256'] == CONTRACT
    output = Path('/output')
    base = controls = None
    began = time.monotonic()
    report = dict(task_id=task.id, worker=os.environ.get('CLEARML_WORKER_ID'),
                  entry_SHA256=sha(__file__), plan_SHA256=params['General/plan_SHA256'],
                  sequence='0008', seed=1337, original_six_predicates_and_factor_tolerances_unchanged=True,
                  numerical_execution_started=False, automatic_retry=False, full46_accepted=False,
                  started_worker_clock=datetime.datetime.now().astimezone().isoformat())
    error = None
    fallback = Path.cwd()/('0008-admission-failure-'+task.id+'.json')
    try:
        report['resources'] = resources(report['worker'],task.id)
        source_directory = Path('/clearml_agent_cache')/('rbf1337-0008-source-packages-'+task.id)
        source_directory.mkdir(mode=0o755,exist_ok=False)
        base = source_directory
        controls = Path('/rbf1337-0008-controls-'+task.id)
        controls.mkdir(mode=0o755,exist_ok=False)
        for name,pin in SOURCES.items():
            assert Path(name).name == name
            raw = base64.b64decode(pin['base64'],validate=True)
            assert len(raw) == pin['bytes'] and hashlib.sha256(raw).hexdigest() == pin['sha256']
            with (controls/name).open('xb') as stream:
                stream.write(raw)
            (controls/name).chmod(0o444)
        shared = module('frozen_shared_source_helpers',controls/'shared_source_admission.py',SOURCES['shared_source_admission.py']['sha256'])
        source_reader = module('frozen_registered_original7_reader',controls/'verify_registered_source_seven.py',SOURCES['verify_registered_source_seven.py']['sha256'])
        source = json.loads((controls/'original-source-and-capacity-inputs.json').read_bytes())
        save(output/'dispatch-plan.json',plan)
        save(output/'source-helper-pins.json',{k:{p:v for p,v in d.items() if p!='base64'} for k,d in SOURCES.items()})
        report['source7'] = source_seven(shared,source_reader,source)
        archives = []
        for i,asset in enumerate(ASSETS):
            path = base / ('source-%d.tar' % i)
            archives.append(path)
            shared.download(asset,path)
        R.mkdir(parents=True,exist_ok=False)
        supplement = Path('/rbf1337-0008-supplement-'+task.id)
        supplement.mkdir(exist_ok=False)
        with tarfile.open(archives[0],'r:') as tar:
            raw = tar.extractfile('transport-plan.json').read()
        assert hashlib.sha256(raw).hexdigest() == shared.PLAN_SHA
        transport = json.loads(raw)
        pins = {row['member']:row for row in transport['files']}
        assert len(pins) == 77
        pins['transport-plan.json'] = dict(bytes=len(raw),sha256=shared.PLAN_SHA)
        with tarfile.open(archives[0],'r:') as tar:
            shared.extract(tar,pins,lambda name:shared.target(R,name[len('namespace/'):]) if name.startswith('namespace/') else shared.target(supplement,name))
        inputs = json.loads((supplement/'inputs/input-manifest.json').read_bytes())
        prefix = transport['cache']['destination_parent']
        cachepins = {row['name'][len(prefix):]:row for row in inputs['files'] if row['name'].startswith(prefix)}
        assert len(cachepins) == 32677
        with tarfile.open(archives[1],'r:gz') as tar:
            shared.extract(tar,cachepins,lambda name:shared.target(R/prefix,name))
        job = Path('/job')
        job.mkdir(exist_ok=False)
        with tarfile.open(archives[2],'r:') as tar:
            raw = tar.extractfile('candidate-stage-manifest.json').read()
        assert hashlib.sha256(raw).hexdigest() == MANIFEST
        stage = json.loads(raw)
        assert len(stage['files']) == 19 and stage['total_bytes'] == STAGE
        pins = {row['name']:row for row in stage['files']}
        pins['candidate-stage-manifest.json'] = dict(bytes=len(raw),sha256=MANIFEST)
        with tarfile.open(archives[2],'r:') as tar:
            shared.extract(tar,pins,lambda name:shared.target(job,name))
        optimized = Path('/rbf1337-0008-ordered-'+task.id)
        optimized.mkdir(exist_ok=False)
        with tarfile.open(archives[3],'r:') as tar:
            raw = tar.extractfile('optimized-source-manifest.json').read()
        assert hashlib.sha256(raw).hexdigest() == OPTIMIZED
        pins = dict(json.loads(raw)['files'])
        pins['optimized-source-manifest.json'] = dict(bytes=len(raw),sha256=OPTIMIZED)
        with tarfile.open(archives[3],'r:') as tar:
            shared.extract(tar,pins,lambda name:shared.target(optimized,name))
        for source_dir,target in [(supplement/'inputs',Path('/inputs')),(supplement/'factor-source',Path('/factor-source')),
                                  (supplement/'reference',Path('/reference')),(job/'sample',Path('/sample')),
                                  (job/'runtime',Path('/runtime'))]:
            hardlink_tree(source_dir,target)
        roots = [R,job,supplement,optimized,controls,*map(Path,['/inputs','/factor-source','/reference','/sample','/runtime'])]
        report['root_owned_immutable_input_files'] = freeze_inputs(roots)
        output.chmod(0o755)
        os.chown(output,65534,65534)
        (output/'tmp').mkdir(mode=0o755)
        os.chown(output/'tmp',65534,65534)
        report['preflight'] = restricted_run(controls,['/job/preflight_first0008_complete_cache_candidate.py',CONTRACT],'source-preflight')
        assert shutil.disk_usage(output).free > 2*DECODED+4*UPPER+2*1024**3+RESERVE
        report['numerical_execution_started'] = True
        save(output/'numeric-launch-once.json',dict(entry_SHA256=sha(optimized/'run_0008_ordered_overlay.py'),
             contract_SHA256=CONTRACT, child_launcher_SHA256=sha(controls/'restrict_numerical_child.py'),
             actual_preflight_exit_code=0, automatic_retry=False))
        report['numeric'] = restricted_run(controls,[str(optimized/'run_0008_ordered_overlay.py'),
             '--manifest',str(optimized/'optimized-source-manifest.json'),'--manifest-sha256',OPTIMIZED,
             '--contract','/job/first0008-complete-cache-candidate-contract.json','--contract-sha256',CONTRACT,
             '--output','/output/verification'],'numeric')
        reader = module('frozen0008_report_reader',controls/'verify_0008_numerical_reports.py',SOURCES['verify_0008_numerical_reports.py']['sha256'])
        report['numerical_report_checks'] = reader.verify_reports(job,output/'verification',job/'candidate-stage-manifest.json',controls/'postcheck_original_rank6_completed.py')
        save(output/'original-numerical-report-checks.json',report['numerical_report_checks'])
        report.update(status='numerical_components_passed_pending_independent_complete_readback',
                      complete_registered_artifact_readback_pending=True, final_sequence_accepted=False)
    except BaseException as exc:
        error = exc
        report.update(status='failed_preserve_no_retry',error_type=type(exc).__name__,error=str(exc))
    finally:
        report['monotonic_wall_seconds'] = time.monotonic()-began
        report['finished_worker_clock'] = datetime.datetime.now().astimezone().isoformat()
        report_path = output/'execution.json' if base else fallback
        save(report_path,report)
        assert task.upload_artifact('execution',artifact_object=str(report_path),delete_after_upload=False,wait_on_upload=True,retries=0)
        if base:
            archive,manifest = archive_output(base,output)
            for key,path in [('complete-output',archive),('complete-output-manifest',manifest)]:
                assert task.upload_artifact(key,artifact_object=str(path),delete_after_upload=False,wait_on_upload=True,retries=0)
    if error is not None:
        raise error
    task.close()


if __name__ == '__main__':
    main()
