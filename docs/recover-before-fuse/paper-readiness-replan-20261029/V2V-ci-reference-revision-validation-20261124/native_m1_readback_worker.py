"""Independent M1 archive readback and pinned geometry conversion on ClearML."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import urlsplit

from clearml import StorageManager, Task

CASES = __CASES__
PARALLEL_UNITS = __CASES__
INPUTS = __INPUTS__
METHOD = INPUTS.get('method', 'M1')
PREFIX = METHOD.lower()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(record):
    asset = Task.get_task(task_id=record['task']).artifacts[record['key']]
    uri = urlsplit(asset.url)
    assert uri.scheme == 'http' and uri.netloc in {'10.100.34.118:8081', '10.100.35.118:8081'}
    assert asset.hash == record['sha256'] and asset.size == record['size']
    local = Path(StorageManager.get_local_copy(
        uri._replace(netloc='10.100.34.118:8081').geturl(), extract_archive=False))
    assert local.stat().st_size == record['size'] and sha(local) == record['sha256']
    return local


def install_priority_oracle(root, package, reference_root=Path('/Volumes/Data/test/recover-before-fuse/source-freezes')):
    for relative, record in package['references'].items():
        target = reference_root/relative
        assert target.resolve().is_relative_to(reference_root)
        assert not any(path.is_symlink() for path in (target, *target.parents))
        data = record['source'].encode()
        assert hashlib.sha256(data).hexdigest() == record['sha256']
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with target.open('xb') as out:
                out.write(data)
        assert sha(target) == record['sha256']
    engine = root/'restricted-priority-trajectory.py'
    engine.write_bytes(package['engine'].encode())
    assert sha(engine) == package['engine_sha256']
    return engine


def run(group):
    from collect_native_m1 import verify_archive
    from convert_native_m1 import convert

    root = Path(os.environ['M1_READBACK_ROOT'])
    replay = INPUTS['replays'][group]
    pid = os.getpid()
    started = monotonic()
    print(f'NATIVE_READBACK_START {METHOD} {group} {pid} {replay["size"]}', flush=True)
    local = fetch(replay)
    print(f'NATIVE_READBACK_STEP {METHOD} {group} {pid} 1 4 archive_verified {monotonic()-started:.3f}',
          flush=True)
    folder = root / f'cohort{group}'
    folder.mkdir()
    schedule = (root / f'schedule-{group}.jsonl').read_bytes()
    print(f'M1_READBACK_BEGIN {group} {pid}', flush=True)
    events = [json.loads(line) for line in schedule.splitlines()]
    if METHOD == 'M1':
        proof = verify_archive(local, events, group, folder / 'world.jsonl')
    elif METHOD == 'geometry':
        proof = verify_archive(local,events,group,folder/'world.jsonl',METHOD,INPUTS['geometry_pins'][group])
    elif 'identity_pins' in INPUTS:
        proof = verify_archive(local,events,group,folder/'world.jsonl',METHOD,
                               identity_pins=INPUTS['identity_pins'][group])
    else:
        proof = verify_archive(local, events, group, folder / 'world.jsonl', METHOD)
        assert proof['checkpoint_sha256'] == INPUTS['checkpoint_pins'][group // 3]
    proof.update(task=replay['task'], artifact_sha256=replay['sha256'])
    replay_receipt = folder / 'independent-replay.json'
    replay_receipt.write_text(json.dumps(proof))
    if METHOD == 'M4' and 'birth_audit_sources' in INPUTS:
        from audit_native_m4_birth_scores import verify_birth_archive

        with TemporaryDirectory(dir=folder, prefix='birth-audit-') as scratch:
            birth = verify_birth_archive(local, Path(scratch), group, proof)
        birth['replay_receipt_sha256'] = sha(replay_receipt)
        birth['source_sha256'] = {
            name: hashlib.sha256(text.encode()).hexdigest()
            for name, text in INPUTS['birth_audit_sources'].items()
        }
        (folder/'independent-birth-score.json').write_text(json.dumps(birth))
    print(f'NATIVE_READBACK_STEP {METHOD} {group} {pid} 2 4 replay_verified {monotonic()-started:.3f}',
          flush=True)
    convert(group, folder, proof)
    birth_receipt = folder/'independent-birth-score.json'
    if birth_receipt.is_file():
        conversion_receipt = folder/'independent-conversion.json'
        converted = json.loads(conversion_receipt.read_bytes())
        converted['birth_score_receipt_sha256'] = sha(birth_receipt)
        conversion_receipt.write_text(json.dumps(converted, indent=2, allow_nan=False)+'\n')
    print(f'NATIVE_READBACK_STEP {METHOD} {group} {pid} 3 4 geometry_verified {monotonic()-started:.3f}',
          flush=True)
    archive = root / f'{PREFIX}-converted-{group}.tar.gz'
    with tarfile.open(archive, 'w:gz', compresslevel=2) as tar:
        for name in ('manifest.json', 'ground_truth.jsonl', 'predictions.jsonl', 'conversion-receipt.json', 'identity-map.json'):
            tar.add(folder / 'converted' / name, arcname='converted/' + name)
        for name in ('independent-replay.json', 'independent-conversion.json'):
            tar.add(folder / name, arcname=name)
        if birth_receipt.is_file():
            tar.add(birth_receipt, arcname=birth_receipt.name)
    return group, archive, pid, started


if __name__ == '__main__':
    assert CASES == PARALLEL_UNITS
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference', task_name=f'V2V {METHOD} independent readback conversion',
                     auto_connect_frameworks=False)
    with TemporaryDirectory(prefix='m1-readback-') as work:
        root = Path(work)
        with tarfile.open(fetch(INPUTS['conversion'])) as tar:
            tar.extractall(root, filter='data')
        # Pinned original manifests contain absolute paths. Recreate the exact bytes in the task container.
        absolute = root / 'absolute'
        for staged in absolute.rglob('*'):
            if not staged.is_file():
                continue
            target = Path('/') / staged.relative_to(absolute)
            assert target.is_relative_to('/Volumes/Data/test/recover-before-fuse/artifacts')
            assert not any(path.is_symlink() for path in (target, *target.parents))
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert sha(target) == sha(staged)
            else:
                with staged.open('rb') as source, target.open('xb') as destination:
                    shutil.copyfileobj(source, destination)
        with tarfile.open(fetch(INPUTS['schedules'])) as tar:
            specs = json.load(tar.extractfile('inputs.json'))
            for group in CASES:
                path = root / f'schedule-{group}.jsonl'
                path.write_bytes(tar.extractfile(specs[group]['schedule']).read())
                assert sha(path) == specs[group]['schedule_sha256']
        if METHOD.startswith('mht-'):
            repo = root/'repo'
            sys.path.insert(0, str(repo))
            for relative, source in INPUTS['mht_audit_sources'].items():
                path = repo/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
        if 'birth_audit_sources' in INPUTS:
            audit_root = root/'birth-audit-sources'
            for relative, text in INPUTS['birth_audit_sources'].items():
                path = audit_root/relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            sys.path.insert(0, str(audit_root))
        if 'priority_oracle' in INPUTS:
            oracle_path = install_priority_oracle(root, INPUTS['priority_oracle'])
            os.environ['V2V_RESTRICTED_PRIORITY_ORACLE'] = str(oracle_path)
        for script in (root / 'repo/docs/recover-before-fuse').rglob('collect_native_m1.py'):
            if METHOD != 'M1':
                script.write_text(INPUTS['verifier'])
            sys.path.insert(0, str(script.parent))
        os.environ['M1_READBACK_ROOT'] = str(root)
        failed = []
        with ProcessPoolExecutor(4) as pool:
            futures = {pool.submit(run, group): group for group in CASES}
            for future in as_completed(futures):
                try:
                    group, archive, pid, started = future.result()
                    assert task.upload_artifact(f'{PREFIX}-converted-{group}', archive, wait_on_upload=True)
                    print(f'NATIVE_READBACK_STEP {METHOD} {group} {pid} 4 4 archive_published {monotonic()-started:.3f}',
                          flush=True)
                    print(f'M1_READBACK_CONVERSION_COMPLETE {group}', flush=True)
                except Exception as error:
                    group = futures[future]
                    failed.append(group)
                    replay_proof = root / f'cohort{group}' / 'independent-replay.json'
                    if replay_proof.is_file():
                        task.upload_artifact(f'{PREFIX}-replay-proof-{group}', replay_proof, wait_on_upload=True)
                    print(f'M1_READBACK_CONVERSION_FAILURE {group} {error!r}', flush=True)
        if failed:
            raise RuntimeError(f'M1 conversion groups failed: {failed}')
    task.close()
