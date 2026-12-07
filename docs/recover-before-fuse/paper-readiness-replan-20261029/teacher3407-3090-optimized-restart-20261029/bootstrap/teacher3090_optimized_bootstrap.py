"""Reviewed template: no execution until independently published and authorized.

Eight independent whole-sequence processes; no arithmetic/trajectory split.
All original archives, source bytes, failed outputs and old workroot are retained.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import concurrent.futures
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback

PINS = {'overlay_sha256': 'b951174d097f987d870bff55a8cc6f5938a9ea5052477b7a2b6fd6c29e7d0014', 'overlay_bytes': 11509760, 'overlay_files': {'candidate-input-manifest.json': {'bytes': 5681163, 'sha256': '235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'}, 'join_mixed_teacher_numeric.py': {'bytes': 10287, 'sha256': '0f26f4085759bd3bb056df6d99724397b8b84741e0fd8f09acd9ab83da1b056e'}, 'jumps_once.py': {'bytes': 5300, 'sha256': 'ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956'}, 'jumps_synthetic_controls.json': {'bytes': 9379, 'sha256': '8a0dcabf6a078c9ab310f93cb42680624d13e5900968aa8e8d6967032d429808'}, 'linux_full0087_pair.py': {'bytes': 17657, 'sha256': 'e3da1de9be7ed3f47e725f6f260b43d08d18986c54c9a533b3c8fcc840010b6e'}, 'linux_full0087_readback.py': {'bytes': 8527, 'sha256': '37acca0d7d29135fe7a50a8f5c0404373dd07fde9f34b52c05e0569eb2811c50'}, 'linux_synthetic_preflight.py': {'bytes': 5082, 'sha256': '9763fc919bca5fdcbc7e2d5c33bcf5ff579278f3549c1729861a8558a7dfa0eb'}, 'original-input-manifest.json': {'bytes': 5677031, 'sha256': '28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04'}, 'original0087-byte-readback.json': {'bytes': 1316, 'sha256': '1c44674e08d533986b1438b19adbabd936c94cb17bbac7cf30cdd284251c98f2'}, 'original0087-reference.json': {'bytes': 9833, 'sha256': 'e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'}, 'prepare_mixed_numeric_manifest.py': {'bytes': 7858, 'sha256': '1f5abb419499f60fbd9f8de81013320f4a14c654ee896848e0a3e2693d94e61a'}, 'run_mixed_teacher_numeric.py': {'bytes': 13520, 'sha256': 'e019b98fb2f3b07deef6754b94c3cd496b9e9be08b27b355fe8ac4af6cbfa085'}, 'summary_contract.py': {'bytes': 1629, 'sha256': '82ba3253ffd33ead3b80389b208debdfb4c4f787336ead4a74e3876c2df6175f'}, 'synthetic_snapshot_fixture.py': {'bytes': 5520, 'sha256': 'f2a9748172de9f174bd25b373d0016ad05f987a9d2a435c305455aa8435f0b53'}, 'teacher_jumps_scope.py': {'bytes': 5032, 'sha256': '8d60af6f26d864777f7c7b0841200f249ec3e05ace7f3afbc4b7438c4ad731c3'}, 'validate_mixed_native_provenance.py': {'bytes': 1520, 'sha256': '4f01e96d50144ab62ecda5e5178f9bfb1cfae4417aa60a6b00510ad6d9fde23c'}, 'validate_mixed_teacher_receipt.py': {'bytes': 4193, 'sha256': '121fe20066a8cc39e5071def370b569a6e61a257d0509917585269fdc10eedd9'}, 'verification-entry.py': {'bytes': 18337, 'sha256': 'a92fcc7876a8b304b61f3fb0520a2d0bdca58c67fde3409b5c3ad0c874de9f9a'}, 'verification-reader.py': {'bytes': 7928, 'sha256': '42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'}}, 'manifest_sha256': '235690ce3e619606add1c7ebd8a09f8d2e107e321f53e9d0e0829943891d0120'}
OLD = '8c007e2ab4a84fc0985ddbf0cfedf94b'
IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
BASE_SHA = 'b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
BASE_BYTES = 38287360
RUNTIME_SHA = 'c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
OLDROOT = Path('/clearml_agent_cache') / ('teacher-full46-independent-' + OLD)
RESERVE = 454501766510
FULL_FREE = 700 * 1024**3


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def ref(path):
    path = Path(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def emit(**value):
    print(json.dumps(dict(observed_epoch=time.time(), **value)), flush=True)


def checked_json(text, digest):
    assert hashlib.sha256(text.encode()).hexdigest() == digest
    return json.loads(text)


def ordinary(path):
    path = Path(path)
    assert path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents))
    return path


def extract_flat(path, destination, expected=None):
    seen = set()
    with tarfile.open(path) as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            assert member.isfile() and len(name.parts) == 1 and name.name not in ('', '.', '..')
            assert member.name not in seen
            if expected is not None:
                assert member.name in expected and member.size == expected[member.name]['bytes']
            raw = archive.extractfile(member).read()
            if expected is not None:
                assert hashlib.sha256(raw).hexdigest() == expected[member.name]['sha256']
            target = destination / name.name
            if target.exists():
                target.rename(destination / ('preserved-original-' + name.name))
            with target.open('xb') as stream:
                stream.write(raw)
            seen.add(member.name)
    if expected is not None:
        assert seen == set(expected)
    return seen


def run_dynamic(rows, width, operation):
    """No prequeued futures: failure prevents further dispatch; in-flight finish."""
    assert width >= 1 and len({r['sequence_id'] for r in rows}) == len(rows)
    pending = iter(rows); active = {}; results = []; failures = []; launched = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
        def fill():
            while not failures and len(active) < width:
                try:
                    row = next(pending)
                except StopIteration:
                    return
                launched.append(row['sequence_id'])
                active[pool.submit(operation, row)] = row['sequence_id']
        fill()
        while active:
            done, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
            # Inspect the entire completed set before filling, including failures.
            for future in done:
                sid = active.pop(future)
                try:
                    results.append(future.result())
                except BaseException:
                    failures.append(dict(sequence_id=sid, traceback=traceback.format_exc()))
            fill()
    assert len(launched) == len(set(launched))
    return dict(results=results, failures=failures, launched=launched,
                unlaunched=[r['sequence_id'] for r in rows if r['sequence_id'] not in launched],
                automatic_retry=False, in_flight_terminated=False)


def physical_identity(auth, worker, visible, active, actual, full):
    """Inventory index and Linux DeviceMinor are separate namespaces."""
    indices = {int(x) for x in worker.split(':gpu')[1].split(',')}
    assert actual and len(set(actual.values())) == len(actual)
    assert not (active & visible)
    if full:
        assert auth['physical_identity_basis'] == 'device_minor'
        assert 'expected_host_index_uuid' not in auth
        expected = {int(k): v for k, v in auth['expected_host_uuid_by_minor'].items()}
        assert set(expected) == set(range(8)) and len(set(expected.values())) == 8
        assert actual == expected and visible == {expected[i] for i in indices}
        return dict(basis='device_minor', expected_host_uuid_by_minor=expected,
                    observed_proc_device_minor_uuid=actual, visible_UUIDs=sorted(visible),
                    inventory_index_assumed_equal_to_device_minor=False)
    assert auth['physical_identity_basis'] == 'whole_host_inventory_index_uuid'
    assert 'expected_host_uuid_by_minor' not in auth
    expected = {int(k): v for k, v in auth['expected_host_index_uuid'].items()}
    assert set(expected) == set(range(8)) and len(set(expected.values())) == 8
    assert indices in ({0, 1, 2, 3}, {4, 5, 6, 7})
    assert visible == {expected[i] for i in indices}
    assert visible <= set(actual.values()) <= set(expected.values())
    return dict(basis='whole_host_inventory_index_uuid', expected_host_index_uuid=expected,
                observed_proc_device_minor_uuid=actual, visible_UUIDs=sorted(visible),
                inventory_index_assumed_equal_to_device_minor=False)


class ProgressRelay:
    def __init__(self, path, sequence):
        self.path = Path(path); self.sequence = sequence; self.offset = 0; self.pending = b''
    def poll(self, final=False):
        if not self.path.exists():
            return
        size = self.path.stat().st_size
        assert size >= self.offset, 'Child log truncated'
        with self.path.open('rb') as stream:
            stream.seek(self.offset); self.pending += stream.read(1024 * 1024); self.offset = stream.tell()
        while b'\n' in self.pending:
            line, self.pending = self.pending.split(b'\n', 1); self.forward(line)
        while len(self.pending) > 65536:
            self.forward(self.pending[:65536], True); self.pending = self.pending[65536:]
        if final and self.offset == size and self.pending:
            self.forward(self.pending, True); self.pending = b''
    def forward(self, raw, partial=False):
        if not raw:
            return
        text = raw.decode('utf8', errors='replace')
        try:
            record = json.loads(text)
        except ValueError:
            record = None
        emit(phase='sequence_internal_progress' if isinstance(record, dict) else 'sequence_child_log',
             sequence=self.sequence, child_record=record,
             child_text=None if isinstance(record, dict) else text, partial_line=partial)


def main():
    assert not sys.flags.optimize and sys.platform == 'linux'
    import numpy
    import psutil
    import requests
    from clearml import Task
    from clearml.backend_api.session import Session
    assert numpy.__version__ == '1.26.4'
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                     task_name='teacher3407 optimized source-preserving independent audit',
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_connect_arg_parser=False, output_uri='http://10.100.34.118:8081')
    params = task.get_parameters(); mode = params['General/mode']
    assert mode in ('linux_full0087_qualification', 'remaining45')
    full = mode == 'remaining45'; width = 8 if full else 1
    auth = checked_json(params['General/human_authorization_json'], params['General/human_authorization_sha256'])
    assert auth['kind'] == 'teacher3407_optimized_one_execution_authorization_v1'
    assert auth['old_task'] == OLD and auth['mode'] == mode and auth['execution_count'] == 1
    assert auth['bootstrap_sha256'] == sha(__file__) and auth['candidate_overlay_sha256'] == PINS['overlay_sha256']
    assert auth['candidate_manifest_sha256'] == PINS['manifest_sha256']
    assert auth['CUDA_disabled'] and not auth['automatic_retry'] and auth['parallel_sequences'] == width
    assert auth['frozen_image'] == IMAGE
    assert auth['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and auth['factor_ATOL_RTOL'] == [1e-4, 1e-4]
    task.reload(); assert task.data.to_dict()['container']['image'] == IMAGE
    worker = os.environ['CLEARML_WORKER_ID']; assert worker in auth['eligible_workers']
    if full:
        assert worker == '10.100.34.27-3090:gpu0,1,2,3,4,5,6,7'
    else:
        assert worker in ('ubuntu26-2:gpu0,1,2,3', 'ubuntu26-2:gpu4,5,6,7')
    command = lambda args: subprocess.check_output(args, text=True, timeout=30)
    visible = set(command(['nvidia-smi', '--query-gpu=uuid', '--format=csv,noheader']).split())
    active = set(command(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader']).split())
    actual = {}
    for path in Path('/proc/driver/nvidia/gpus').glob('*/information'):
        fields = {line.partition(':')[0].strip(): line.partition(':')[2].strip()
                  for line in path.read_text().splitlines() if ':' in line}
        if 'Device Minor' in fields and 'GPU UUID' in fields:
            actual[int(fields['Device Minor'])] = fields['GPU UUID']
    physical = physical_identity(auth, worker, visible, active, actual, full)
    session = Session()
    def api(service, action, payload):
        r = session.send_request(service, action, json=payload); r.raise_for_status()
        body = r.json(); assert body['meta']['result_code'] == 200; return body['data']
    peers = [w for w in api('workers', 'get_all', {'last_seen': 120})['workers']
             if w['id'].split(':gpu')[0] == worker.split(':gpu')[0]]
    assert len(peers) == 3
    own = False
    for item in peers:
        owner = item.get('task'); owner = owner.get('id') if isinstance(owner, dict) else owner
        if item['id'] == worker:
            assert owner == task.id; own = True
        else:
            # Qualification uses the idle host conservatively, not just one GPU view.
            assert not owner, 'Another worker owns host resources'
    assert own
    os.environ['NVIDIA_VISIBLE_DEVICES'] = 'void'
    base = ordinary('/clearml_agent_cache')
    assert base.is_dir() and os.access(base, os.W_OK) and base.stat().st_dev != Path('/').stat().st_dev
    assert len(os.sched_getaffinity(0)) >= (8 if full else 1)
    assert psutil.virtual_memory().available >= (64 if full else 2) * 1024**3
    assert shutil.disk_usage(base).free >= (FULL_FREE if full else 10 * 1024**3)
    root = base / ('teacher-jumps-once-' + task.id); root.mkdir(exist_ok=False)
    assert root != OLDROOT
    for name in ('tmp', 'driver', 'outputs', 'archives', 'preserved-small-evidence'):
        (root / name).mkdir()
    os.environ['TMPDIR'] = str(root / 'tmp')
    write(root / 'attempt.json', dict(started_epoch=time.time(), task_id=task.id, mode=mode,
          worker=worker, frozen_image=IMAGE, authorization=auth, automatic_retry=False, cleanup=False))
    upload_lock = threading.Lock()
    def upload(name, path):
        with upload_lock:
            task.upload_artifact(name, artifact_object=str(path), wait_on_upload=True)
    upload('attempt', root / 'attempt.json')
    def fetch(url, path, digest, size):
        assert url.startswith('http://10.100.34.118:8081/') and size > 0 and len(digest) == 64
        h = hashlib.sha256(); count = 0
        with requests.get(url, headers={'Authorization': 'Bearer ' + session.token, 'Accept-Encoding': 'identity'},
                          stream=True, timeout=(20, 120), allow_redirects=False) as response:
            assert response.status_code == 200 and response.headers.get('Content-Encoding', 'identity') in ('', 'identity')
            response.raw.decode_content = False
            with path.open('xb') as stream:
                for block in iter(lambda: response.raw.read(4 * 1024**2), b''):
                    count += len(block); assert count <= size; stream.write(block); h.update(block)
        assert count == size and h.hexdigest() == digest and sha(path) == digest
    try:
        if full:
            preservation = checked_json(params['General/predecessor_preservation_json'], params['General/predecessor_preservation_sha256'])
            assert preservation.get('old_task', preservation.get('task_id')) == OLD
            assert preservation['registered_evidence_preserved'] and preservation['old_task_stopped']
            old = Task.get_task(task_id=OLD); old.reload(); assert str(old.status) in ('stopped', 'completed', 'failed')
            qualified = Task.get_task(task_id=params['General/linux_qualification_task_id']); qualified.reload()
            assert str(qualified.status) == 'completed'
            key = params['General/linux_qualification_artifact_key']; assert key == 'linux-full0087-qualified'
            registered = next(a for a in qualified.data.to_dict()['execution']['artifacts'] if a['key'] == key)
            assert registered['uri'] == params['General/linux_qualification_url']
            assert registered['hash'] == params['General/linux_qualification_sha256']
            assert registered['content_size'] == int(params['General/linux_qualification_bytes'])
            proof = root / 'linux-full0087-qualified.json'
            fetch(registered['uri'], proof, registered['hash'], registered['content_size'])
            value = json.loads(proof.read_bytes())
            assert value['passed'] and value['paired_digest_and_reports_exact'] and value['actual_run_mixed_entry_qualified']
            assert value['candidate_overlay_sha256'] == PINS['overlay_sha256'] and value['candidate_manifest_sha256'] == PINS['manifest_sha256']
            assert value['frozen_image'] == IMAGE and value['events'] == 20 and value['labels'] == 17307 and value['factor_rows'] == 442
            assert value['semantic_ATOL_RTOL'] == [1e-8, 1e-8] and value['factor_ATOL_RTOL'] == [1e-4, 1e-4]
            write(root / 'predecessor-preservation.json', preservation); upload('predecessor-preservation', root / 'predecessor-preservation.json')
        package = root / 'inputs.tar'
        old_package = OLDROOT / 'inputs.tar'
        if full and old_package.is_file():
            ordinary(old_package); assert old_package.stat().st_size == BASE_BYTES and sha(old_package) == BASE_SHA
            package = old_package
        else:
            assert params['General/input_sha256'] == BASE_SHA
            fetch(params['General/input_url'], package, BASE_SHA, BASE_BYTES)
        stage = root / 'driver'; assert len(extract_flat(package, stage)) == 8
        overlay = root / 'optimized-overlay.tar'
        assert params['General/optimized_overlay_sha256'] == PINS['overlay_sha256']
        fetch(params['General/optimized_overlay_url'], overlay, PINS['overlay_sha256'], PINS['overlay_bytes'])
        extract_flat(overlay, stage, PINS['overlay_files'])
        sys.path.insert(0, str(stage))
        from run_mixed_teacher_numeric import read_manifest, stage_frozen_runtime
        manifest = stage / 'candidate-input-manifest.json'; data = read_manifest(manifest, PINS['manifest_sha256'])
        runtime = stage / 'runtime-and-references.tar.gz'; assert sha(runtime) == RUNTIME_SHA
        transport = json.loads((stage / 'archive-transport.json').read_bytes())
        assert set(transport) == {r['sequence_id'] for r in data['rows']}
        rows = sorted([r for r in data['rows'] if (r['sequence_id'] != '0087') == full], key=lambda r: r['sequence_id'])
        assert len(rows) == (45 if full else 1)
        refs = root / 'references'; refs.mkdir(); reference_names = set()
        with tarfile.open(runtime) as archive:
            for member in archive:
                if member.name.startswith('references/'):
                    name = PurePosixPath(member.name)
                    assert member.isfile() and len(name.parts) == 2 and name.name not in ('', '.', '..') and name.name not in reference_names
                    with (refs / name.name).open('xb') as stream:
                        shutil.copyfileobj(archive.extractfile(member), stream)
                    reference_names.add(name.name)
        assert reference_names
        inventory = dict(old_root=str(OLDROOT), registered_input_package=ref(package),
                         reused_archives=[], small_evidence=[], unregistered_outputs_numerically_reused=False,
                         old_root_written=False, cleanup=False)
        archive_roots = {}
        for row in rows:
            sid = row['sequence_id']; source = transport[sid]
            assert source['sha256'] == row['archive_sha256'] and source['bytes'] == row['archive_bytes']
            old_archive = OLDROOT / 'archives' / row['source_task'] / (row['artifact'] + '.tar.gz')
            if full and old_archive.is_file():
                ordinary(old_archive)
                assert old_archive.stat().st_size == source['bytes'] and sha(old_archive) == source['sha256']
                inventory['reused_archives'].append(dict(sequence=sid, **ref(old_archive)))
                archive_roots[sid] = OLDROOT / 'archives'
        if full and OLDROOT.is_dir():
            # Strict whitelist of small evidence; never inspect mutable databases as accepted output.
            paths = [*OLDROOT.glob('*.log'), *OLDROOT.glob('*.json'), *OLDROOT.glob('outputs/*/execution.json'),
                     *OLDROOT.glob('outputs/*/independent-targets.json')]
            total = 0
            for path in sorted(paths):
                ordinary(path); assert path.is_file(); total += path.stat().st_size
                assert path.stat().st_size <= 64 * 1024**2 and total <= 256 * 1024**2
                target = root / 'preserved-small-evidence' / path.relative_to(OLDROOT)
                target.parent.mkdir(parents=True, exist_ok=True); before = ref(path)
                with path.open('rb') as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                assert ref(path) == before and sha(target) == before['sha256']
                inventory['small_evidence'].append(dict(source=before, copy=ref(target), numerical_reuse=False))
                upload('predecessor-small-' + str(len(inventory['small_evidence'])), target)
        write(root / 'source-reuse-inventory.json', inventory); upload('source-reuse-inventory', root / 'source-reuse-inventory.json')
        retained = sum(sum(m['bytes'] for m in row['storage']['members']) for row in rows)
        missing = sum(row['archive_bytes'] for row in rows if row['sequence_id'] not in archive_roots)
        with tarfile.open(runtime) as archive:
            runtime_bytes = sum(m.size for m in archive if m.isfile() and m.name.startswith('runtime/'))
        concurrent_peak = sum(sorted([sum(m['bytes'] for m in r['storage']['members']) for r in rows], reverse=True)[:width])
        required = max(FULL_FREE, RESERVE + retained + missing + len(rows) * runtime_bytes + 2 * 1024**3) if full else 10 * 1024**3
        assert shutil.disk_usage(base).free > required
        assert psutil.virtual_memory().available >= (64 if full else 2) * 1024**3
        admission = dict(purpose='independent_teacher_numeric', resource_admission_passed=True,
             input_manifest_sha256=PINS['manifest_sha256'], CUDA_disabled=True, CPU_affinity=sorted(os.sched_getaffinity(0)),
             reserved_shared_disk_bytes=RESERVE if full else 0, worker=worker, physical_GPU_UUIDs=sorted(visible),
             host_GPU_UUID_by_minor=actual, physical_identity=physical,
             parallel_sequences=width, numpy=numpy.__version__,
             work_free_bytes=shutil.disk_usage(base).free, available_RAM=psutil.virtual_memory().available,
             all_retained_sequence_bytes=retained, missing_archive_bytes=missing,
             eight_concurrent_input_peak_bytes=concurrent_peak, all_retained_runtime_bytes=len(rows) * runtime_bytes,
             required_free_bytes=required, cleanup=False)
        admission_path = root / 'resource-admission.json'; write(admission_path, admission)
        admission_sha = sha(admission_path); upload('resource-admission', admission_path)
        def obtain(row):
            sid = row['sequence_id']
            if sid in archive_roots:
                return archive_roots[sid]
            source = transport[sid]; folder = root / 'archives' / row['source_task']; folder.mkdir(exist_ok=True)
            target = folder / (row['artifact'] + '.tar.gz')
            emit(phase='sequence_download_begin', sequence=sid, bytes=source['bytes'])
            fetch(source['url'], target, source['sha256'], source['bytes']); archive_roots[sid] = root / 'archives'
            emit(phase='sequence_download_complete', sequence=sid, sha256=sha(target))
            return root / 'archives'
        def child(args, log, label):
            relay = ProgressRelay(log, label); start = time.monotonic(); previous = None
            with log.open('x') as stream:
                process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, env=os.environ.copy())
                emit(phase='sequence_numeric_begin', sequence=label, started_epoch=time.time(), PID=process.pid)
                while True:
                    try:
                        code = process.wait(timeout=60); break
                    except subprocess.TimeoutExpired:
                        relay.poll()
                        try:
                            p = psutil.Process(process.pid); cpu = p.cpu_times(); current = cpu.user + cpu.system
                            emit(phase='sequence_CPU_sample', sequence=label, wall_seconds=time.monotonic()-start,
                                 CPU_seconds=current, CPU_increment_seconds=None if previous is None else current-previous,
                                 RSS_bytes=p.memory_info().rss, log_bytes=log.stat().st_size,
                                 last_log_write_epoch=log.stat().st_mtime)
                            previous = current
                        except psutil.NoSuchProcess:
                            pass
            relay.poll(final=True)
            while relay.offset < log.stat().st_size:
                relay.poll(final=True)
            upload('log-' + label, log)
            receipt = log.with_suffix('.execution.json')
            write(receipt, dict(exit_code=code, wall_seconds=time.monotonic()-start, automatic_retry=False))
            upload('process-' + label, receipt)
            assert code == 0, 'Child failed: ' + label
        def one(row):
            sid = row['sequence_id']; archive_root = obtain(row); output = root / 'outputs' / sid
            args = [sys.executable, '-u', str(stage / 'run_mixed_teacher_numeric.py'), '--manifest', str(manifest),
                    '--manifest-sha256', PINS['manifest_sha256'], '--sequence', sid, '--runtime-package', str(runtime),
                    '--reference-bundle', str(refs), '--output', str(output), '--resource-admission', str(admission_path),
                    '--resource-admission-sha256', admission_sha, '--archive-root', str(archive_root)]
            try:
                child(args, root / (sid + '.log'), sid)
            finally:
                if (output / 'execution.json').is_file():
                    upload('execution-' + sid, output / 'execution.json')
            report = output / 'independent-targets.json'; assert report.is_file()
            upload('independent-targets-' + sid, report)
            emit(phase='sequence_independent_complete', sequence=sid, report_sha256=sha(report))
            return dict(sequence_id=sid, path=sid + '/independent-targets.json', sha256=sha(report))
        if not full:
            row = rows[0]; ar = obtain(row); archive = ar / row['source_task'] / (row['artifact'] + '.tar.gz')
            qualification_runtime = root / 'qualification-runtime'
            stage_frozen_runtime(runtime, qualification_runtime, data['source_bindings'], row['source_task'])
            config = root / 'pair-config.json'
            write(config, dict(kind='teacher3407_linux_full0087_pair_configuration_v1', root=str(root),
                  runtime=str(qualification_runtime), archive=str(archive), admission=str(admission_path), admission_sha256=admission_sha))
            pair = root / 'paired0087'
            child([sys.executable, '-u', str(stage / 'linux_synthetic_preflight.py'), '--runtime', str(qualification_runtime),
                   '--output', str(root / 'linux-synthetic-controls.json')], root / 'synthetic.log', 'synthetic')
            upload('linux-synthetic-controls', root / 'linux-synthetic-controls.json')
            child([sys.executable, '-u', str(stage / 'linux_full0087_pair.py'), '--config', str(config),
                   '--config-sha256', sha(config), '--output', str(pair)], root / 'pair.log', 'paired0087')
            child([sys.executable, '-u', str(stage / 'linux_full0087_readback.py'), '--output', str(pair)],
                  root / 'pair-readback.log', 'paired-readback')
            one(row)
            actual_report = json.loads((root / 'outputs/0087/independent-targets.json').read_bytes())
            for phase in ('numeric', 'trajectory'):
                paired = json.loads((pair / ('candidate-' + phase + '-result.json')).read_bytes())['frozen_result']
                assert {k: v for k, v in actual_report[phase].items() if k != 'elapsed_seconds'} == {k: v for k, v in paired.items() if k != 'elapsed_seconds'}
                assert actual_report[phase]['events'] == 20 and actual_report[phase]['labels'] == 17307
                assert actual_report[phase]['atol'] == actual_report[phase]['rtol'] == 1e-8
            assert actual_report['native_streams']['labels'] == 17307
            assert actual_report['original_factors']['rows'] == 442
            assert actual_report['original_factors']['atol'] == actual_report['original_factors']['rtol'] == 1e-4
            actual_sources = actual_report['structural_optimization']
            assert actual_sources['independent_numeric_recomputation_preserved']
            assert actual_sources['label_counts'] == {'numeric': {'started': 17307, 'completed': 17307}, 'trajectory': {'started': 17307, 'completed': 17307}}
            for path in sorted(pair.iterdir()):
                if path.is_file() and path.name != 'original0087.sqlite':
                    upload('pair-' + path.name.replace('.', '-'), path)
            paired_readback = json.loads((pair / 'independent-paired-readback.json').read_bytes())
            assert paired_readback['two_phase_candidate_wall_seconds'] < paired_readback['two_phase_baseline_wall_seconds']
            result = root / 'linux-full0087-qualified.json'
            write(result, dict(kind='teacher3407_full0087_linux_paired_qualification_v1', passed=True,
                  task_id=task.id, worker=worker, physical_GPU_UUIDs=sorted(visible), frozen_image=IMAGE,
                  paired_digest_and_reports_exact=True, actual_run_mixed_entry_qualified=True,
                  actual_run_mixed_report=ref(root / 'outputs/0087/independent-targets.json'),
                  candidate_overlay_sha256=PINS['overlay_sha256'], candidate_manifest_sha256=PINS['manifest_sha256'],
                  paired_readback_sha256=sha(pair / 'independent-paired-readback.json'),
                  two_phase_baseline_wall_seconds=paired_readback['two_phase_baseline_wall_seconds'],
                  two_phase_candidate_wall_seconds=paired_readback['two_phase_candidate_wall_seconds'],
                  observed_two_phase_wall_reduction_fraction=paired_readback['observed_two_phase_wall_reduction_fraction'],
                  timing_nonisolated_single_pair=True,
                  local_pair_prerequisite_sha256=auth['local_pair_prerequisite_sha256'], events=20, labels=17307, factor_rows=442,
                  semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4],
                  scientific_full46_qualified=False, numerical_attempt_count=1, automatic_retry=False))
            upload('linux-full0087-qualified', result)
        else:
            execution = run_dynamic(rows, 8, one)
            execution.update(errors=execution['failures'], completed_report_count=len(execution['results']))
            write(root / 'orchestration.json', execution); upload('orchestration', root / 'orchestration.json')
            assert not execution['failures'], execution['failures']
            assert not execution['unlaunched'] and len(execution['results']) == 45
            assert {r['sequence_id'] for r in execution['results']} == {r['sequence_id'] for r in rows}
            index = root / 'report-index.json'; write(index, dict(reports=sorted(execution['results'], key=lambda r: r['sequence_id'])))
            upload('report-index', index)
            contract = root / 'candidate-source-execution-contract.json'
            write(contract, dict(task_id=task.id, input_manifest_sha256=PINS['manifest_sha256'], candidate_overlay_SHA=PINS['overlay_sha256'],
                  expected_sequences=sorted(r['sequence_id'] for r in rows), new_report_count=45,
                  reused_sequence='0087', reused_report_SHA='e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3',
                  reused_report_manifest_SHA='22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9',
                  report_headers_rewritten=False, source_aware_full46_join_still_required=True,
                  full46_accepted=False, priority_training_admitted=False, cleanup=False, parallel_sequences=8))
            upload('candidate-source-execution-contract', contract)
        task.close()
    except BaseException:
        failure = root / 'bootstrap-failure.json'
        if not failure.exists():
            write(failure, dict(at_epoch=time.time(), traceback=traceback.format_exc(), automatic_retry=False, cleanup=False))
        upload('bootstrap-failure', failure)
        # Preserve all completed qualification evidence even if a later check failed.
        for path in sorted((root / 'paired0087').glob('*')):
            if path.is_file() and path.name != 'original0087.sqlite':
                upload('failed-pair-' + path.name.replace('.', '-'), path)
        raise


if __name__ == '__main__':
    main()
