"""Prepared ClearML single-transaction diagnostic. Requires a separate specific grant."""
from pathlib import Path
import hashlib, json, subprocess, sys, tarfile, tempfile, os, uuid
import requests
from clearml import Task
from clearml.backend_api.session import Session
sys.path.insert(0,str(Path(__file__).resolve().parent))
from single_event_common import require, verify, record, sha, database_head, verify_authorization
from run_single_event import write

def admit_original_environment(task, root):
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name', '--format=csv,noheader'], text=True)
    physical = {line.split(',')[0].strip().removeprefix('GPU-').lower() for line in gpu.splitlines() if line.strip()}
    worker_sets = {'ubuntu26-2:gpu0,1,2,3': {'1642eeac-6fb2-2254-4570-96e99452c91c', 'cb25f779-7739-80fd-839f-518b96d9fdce', '9223f2c3-17fd-8061-278c-abafe4c8a1de', 'd19154bd-5c8e-8bbb-f9e3-4692c8fbe550'}, 'ubuntu26-2:gpu4,5,6,7': {'aa47bd10-e273-6056-6ce0-b49771e204fc', '74c7ba00-1d65-9039-988c-45116d2bdf68', 'af7d1583-f687-75c5-b5de-b63f1a114a75', 'fe2b9c44-2d5b-7767-9f4a-fbcf430e20bb'}}
    worker = os.environ.get('CLEARML_WORKER_ID')
    assert worker in worker_sets, 'not an admitted four-card worker'
    assert len(physical) == 4 and physical == worker_sets[worker] and (physical <= set(PLAN['allowed_host_gpu_uuids'])), 'physical GPU set differs; do not initialize CUDA'
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    assert not processes.strip(), 'compute process already present on selected GPUs'
    import shutil
    mem = {x.split(':')[0]: int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith(('MemAvailable:', 'SwapFree:'))}
    assert mem['MemAvailable'] > 8 * 1024 ** 3, 'insufficient available RAM for scoped runtime gate'
    effective_available = mem['MemAvailable']
    cgmax = Path('/sys/fs/cgroup/memory.max')
    cgcurrent = Path('/sys/fs/cgroup/memory.current')
    if cgmax.is_file() and cgcurrent.is_file() and (cgmax.read_text().strip() != 'max'):
        effective_available = min(effective_available, int(cgmax.read_text().strip()) - int(cgcurrent.read_text().strip()))
    assert effective_available > 8 * 1024 ** 3, 'insufficient effective cgroup memory headroom'
    assert shutil.disk_usage(root).free > 454501766510 + 2 * 1024 ** 3, 'preserve teacher disk reserve'
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count() == 4

    def canonical_uuid(value):
        if isinstance(value, (bytes, bytearray)):
            return str(uuid.UUID(bytes=bytes(value)))
        return str(uuid.UUID(str(value).removeprefix('GPU-')))
    actual = {canonical_uuid(torch.cuda.get_device_properties(i).uuid) for i in range(4)}
    assert actual == physical
    assert all(('2080 Ti' in torch.cuda.get_device_name(i) and torch.cuda.get_device_capability(i) == (7, 5) for i in range(4)))
    for item in PLAN['items']:
        p = root / (item['name'] + '.tar.gz')
        h = hashlib.sha256()
        n = 0
        with requests.get(item['url'], headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}), stream=True, allow_redirects=False, timeout=(15, 120)) as r:
            r.raise_for_status()
            r.raw.decode_content = False
            with p.open('xb') as f:
                for b in iter(lambda: r.raw.read(1048576), b''):
                    h.update(b)
                    n += len(b)
                    f.write(b)
        assert n == item['bytes'] and h.hexdigest() == item['sha256']
        extract(p, root / item['name'])
    for name, r in PLAN['dependency_members'].items():
        assert sha(root / 'dependencies' / name) == r['sha256']
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-input', '--no-index', '--no-cache-dir', '--no-deps', '--force-reinstall', *[str(root / 'dependencies' / name) for name in PLAN['dependency_members']]], check=True)
    check = "import numpy,scipy,cryptography,cffi,pycparser,torch,json,importlib.metadata; from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey; print(json.dumps({n:importlib.metadata.version(n) for n in ['numpy','scipy','cryptography','cffi','pycparser']}))"
    versions = json.loads(subprocess.check_output([sys.executable, '-I', '-c', check], text=True).strip())
    assert versions == PLAN['dependency_pins']
    for name, r in PLAN['gate_manifest']['members'].items():
        assert sha(root / 'gate' / name) == r['sha256']
    manifest = root / 'runtime-manifest.json'
    manifest.write_text(json.dumps(PLAN['runtime_manifest']))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', NVIDIA_TF32_OVERRIDE='0')
    reports = []
    for i in range(4):
        out = root / f'device-{i}.json'
        subprocess.run([sys.executable, '-I', str(root / 'gate/check_original_row_runtime.py'), '--runtime', str(root / 'runtime'), '--runtime-manifest', str(manifest), '--inputs', str(root), '--controls', str(root / 'gate/controls'), '--device', f'cuda:{i}', '--output', str(out)], env=env, check=True)
        r = json.loads(out.read_bytes())
        assert r['selected_original_rows_passed']
        reports.append(dict(device=i, sha256=sha(out), rows=sum((len(s['rows']) for s in r['seeds']))))
        task.upload_artifact(f'original-row-device-{i}', artifact_object=str(out), wait_on_upload=True)
    result = dict(dependency_versions=versions, physical_gpu_uuids=sorted(physical), reports=reports, CUDA_runtime_admitted=True, full_replay_accepted=False)
    p = root / 'result.json'
    p.write_text(json.dumps(result, indent=2))
    task.upload_artifact('runtime-admission-result', artifact_object=str(p), wait_on_upload=True)
    import time, threading
    support = root / 'continuation'
    support.mkdir()
    for name, row in PLAN['continuation_files'].items():
        assert Path(name).name == name
        f = support / name
        f.write_text(row['text'])
        assert sha(f) == row['sha256']
    import importlib.util
    overlayspec = importlib.util.spec_from_file_location('declared_output_prefilter_overlay', support / 'apply_verified_output_prefilter.py')
    overlay = importlib.util.module_from_spec(overlayspec)
    overlayspec.loader.exec_module(overlay)
    actual_manifest = root / 'runtime-output-prefilter-manifest.json'
    overlay_receipt = root / 'production-runtime-overlay.json'
    overlay.apply(root / 'runtime', manifest, support / 'persistent_forest_output_prefilter_candidate.py', actual_manifest, overlay_receipt, original_archive_sha256=PLAN['runtime_manifest']['runtime_archive_sha256'])
    manifest = actual_manifest
    task.upload_artifact('production-runtime-overlay', artifact_object=str(overlay_receipt), wait_on_upload=True)
    task.upload_artifact('actual-production-runtime-manifest', artifact_object=str(actual_manifest), wait_on_upload=True)
    units = support / 'execution-units.json'
    unit = json.loads(units.read_bytes())['units'][PLAN['unit_index']]
    import base64
    restored = []
    for record in PLAN['nominal_original_path_assets']:
        target = Path(record['path'])
        assert target.is_absolute() and str(target).startswith(('/Volumes/Data/test/recover-before-fuse/', '/Users/lbin/transvision/docs/recover-before-fuse/'))
        raw = base64.b64decode(record['base64'], validate=True)
        assert len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256']
        assert not any((p.is_symlink() for p in (target, *target.parents)))
        if target.exists():
            assert target.is_file() and sha(target) == record['sha256']
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as f:
                f.write(raw)
        assert sha(target) == record['sha256']
        restored.append({k: record[k] for k in ('path', 'sha256', 'bytes')})
    f = root / 'nominal-original-path-readback.json'
    f.write_text(json.dumps(restored, indent=2))
    task.upload_artifact('nominal-original-path-readback', artifact_object=str(f), wait_on_upload=True)
    return manifest

"""Reviewable tail appended to the frozen admission prefix by the local builder."""

def download_original_failed_archive(original, root, contract):
    source = Task.get_task(task_id=contract['source_task'])
    source.reload()
    require(str(source.status) == 'failed', 'source task terminal changed')
    artifact = source.artifacts['failed-partial-unit']
    pin = contract['failed_archive']
    require(artifact.size == pin['bytes'] and artifact.hash == pin['sha256'], 'registered failed archive differs')
    from urllib.parse import urlsplit
    u = urlsplit(artifact.url)
    require(u.scheme == 'http' and u.hostname == '10.100.34.118' and (u.port == 8081), 'archive host differs')
    target = root / 'original-failed-partial.tar.gz'
    h = hashlib.sha256()
    count = 0
    with requests.get(artifact.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}), stream=True, allow_redirects=False, timeout=(15, 120)) as response:
        response.raise_for_status()
        response.raw.decode_content = False
        with target.open('xb') as stream:
            for block in iter(lambda: response.raw.read(1048576), b''):
                stream.write(block)
                h.update(block)
                count += len(block)
    require(count == pin['bytes'] and h.hexdigest() == pin['sha256'], 'failed archive full readback differs')
    destination = root / 'original-failed-partial'
    original.extract(target, destination)
    database = destination / pin['member']
    verify(database, contract['original_database'])
    require(database_head(database) == contract['original_database_head'], 'failed archive DB head differs')
    write(root / 'failed-source-readback.json', dict(task=source.id, url=artifact.url, archive=dict(bytes=count, sha256=h.hexdigest()), database=record(database), original_failed_task_modified=False))
    return database

def publish_diagnostic_result(task, root, contract, output):
    """Retain a changed copy; reference original bytes only when exactly equal."""
    layout = {'archived': {}, 'identical_original_references': {}}
    members = []
    if output.exists():
        for path in sorted(output.rglob('*')):
            if not path.is_file():
                continue
            name = str(path.relative_to(output))
            pin = record(path)
            if name == 'diagnostic-copy.sqlite' and pin == contract['original_database']:
                layout['identical_original_references'][name] = dict(pin, source_task=contract['source_task'], source_artifact=contract['failed_archive']['artifact'], source_member=contract['failed_archive']['member'])
            else:
                layout['archived']['output/' + name] = pin
                members.append((path, 'output/' + name))
    for name in ('diagnostic-entry-terminal.json', 'failed-source-readback.json', 'single-transaction.log'):
        path = root / name
        if path.is_file():
            layout['archived'][name] = record(path)
            members.append((path, name))
    terminal_path = output / 'terminal.json'
    layout['original_database_preserved'] = json.loads(terminal_path.read_bytes()).get('original_source_and_database_unchanged') if terminal_path.exists() else None
    layout['source_database_never_opened_for_write_by_entry'] = True
    write(root / 'artifact-layout.json', layout)
    archive = root / 'single-transaction-diagnostic.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for path, name in members:
            tar.add(path, arcname=name, recursive=False)
        tar.add(root / 'artifact-layout.json', arcname='artifact-layout.json', recursive=False)
    task.upload_artifact('single-transaction-diagnostic', artifact_object=str(archive), wait_on_upload=True)
    task.reload()
    artifact = task.artifacts['single-transaction-diagnostic']
    require(artifact.hash == sha(archive) and artifact.size == archive.stat().st_size, 'diagnostic artifact registration differs')

def main():
    import argparse, datetime, importlib.util, time
    parser = argparse.ArgumentParser()
    for name in ('contract-sha256', 'authorization'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    contract_path = package / 'single-event-contract.json'
    require(sha(contract_path) == args.contract_sha256, 'contract differs')
    contract = json.loads(contract_path.read_bytes())
    grant = json.loads(Path(args.authorization).read_bytes())
    verify_authorization(grant, args.contract_sha256)
    origin = package / 'unit5-qualified-output-prefilter-bootstrap.py'
    verify(origin, contract['original_bootstrap'])
    spec = importlib.util.spec_from_file_location('source_bound_original_bootstrap', origin)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    globals()['PLAN'] = original.PLAN
    globals()['extract'] = original.extract
    task = Task.init()
    root = Path(tempfile.mkdtemp(prefix='rbf-unit5-single-transaction-'))
    output = root / 'diagnostic-output'
    started = time.perf_counter()
    terminal = {'status': 'entry_failed', 'contract_sha256': args.contract_sha256, 'started_at': datetime.datetime.now().astimezone().isoformat(), 'single_event_only': True, 'automatic_retry': False, 'full81_accepted': False}
    try:
        manifest = admit_original_environment(task, root)
        verify(manifest, contract['actual_runtime_manifest'])
        source_database = download_original_failed_archive(original, root, contract)
        cmd = [sys.executable, '-I', str(package / 'run_single_event.py'), '--runtime', str(root / 'runtime'), '--runtime-manifest', str(manifest), '--inputs', str(root / 'seed1337'), '--database', str(source_database), '--contract', str(contract_path), '--contract-sha256', args.contract_sha256, '--authorization', str(Path(args.authorization).resolve()), '--output', str(output), '--attempt-marker', str(root / 'single-transaction-attempt-once.json'), '--execute-one-authorized-transaction']
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        with (root / 'single-transaction.log').open('x') as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            while child.poll() is None:
                try:
                    stat = Path(f'/proc/{child.pid}/stat').read_text().split(') ', 1)[1].split()
                    cpu = (int(stat[11]) + int(stat[12])) / os.sysconf('SC_CLK_TCK')
                except FileNotFoundError:
                    cpu = None
                trace = output / 'capacity-trace.jsonl'
                print(json.dumps(dict(phase='single_transaction_diagnostic_running', event_ordinal=272, attempt_wall_seconds=time.perf_counter() - started, process_CPU_seconds=cpu, trace_bytes=trace.stat().st_size if trace.exists() else 0, CPU_is_not_proof_of_progress=True)), flush=True)
                time.sleep(30)
        terminal.update(status='diagnostic_child_finished', child_returncode=child.returncode)
        require(child.returncode == 0, 'single diagnostic did not produce the expected measured exception; preserve, no retry')
    except BaseException as error:
        terminal.update(status='entry_failed', error_type=type(error).__name__, error=str(error), traceback=__import__('traceback').format_exc())
        raise
    finally:
        terminal.update(finished_at=datetime.datetime.now().astimezone().isoformat(), entry_wall_seconds=time.perf_counter() - started)
        write(root / 'diagnostic-entry-terminal.json', terminal)
        publish_diagnostic_result(task, root, contract, output)
if __name__ == '__main__':
    main()
