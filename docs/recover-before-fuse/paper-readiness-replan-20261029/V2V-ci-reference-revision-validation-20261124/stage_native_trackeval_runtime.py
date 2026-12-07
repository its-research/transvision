"""Package the three pinned TrackEval wheels for offline Linux x86_64 CPython 3.12."""
import argparse
from email import message_from_bytes
import hashlib
import io
import json
from pathlib import Path
import tarfile
from urllib.parse import urlsplit
from zipfile import ZipFile

from collect_native_clearml import OUT, CoverageReader
from dispatch_native_pair_binding import ROOT, asset
from read_native_metric_receipt import digest

PACKAGE = ROOT/'native-trackeval-linux-cp312-package.json'
UPLOAD = ROOT/'native-trackeval-linux-cp312-upload.json'
VERSIONS = dict(numpy='1.26.4', scipy='1.13.1', shapely='2.0.7')
KEY = 'trackeval-linux-cp312-wheelhouse'


def write(path, value):
    pending = path.with_suffix('.partial')
    pending.write_text(json.dumps(value, indent=2) + '\n')
    pending.replace(path)


def inspect(directory):
    found = {}
    for path in sorted(directory.glob('*.whl')):
        with ZipFile(path) as wheel:
            metadata, = [n for n in wheel.namelist() if n.endswith('.dist-info/METADATA')]
            tags, = [n for n in wheel.namelist() if n.endswith('.dist-info/WHEEL')]
            record = message_from_bytes(wheel.read(metadata))
            wheel_meta = message_from_bytes(wheel.read(tags))
            name, version = record['Name'].lower(), record['Version']
            assert name in VERSIONS and version == VERSIONS[name] and name not in found
            assert 'cp312-cp312-manylinux2014_x86_64' in wheel_meta.get_all('Tag')
        found[name] = dict(path=path, sha256=digest(path))
    assert set(found) == set(VERSIONS)
    return found


def package(directory):
    wheels = inspect(directory)
    lock = ''.join(f"{name}=={VERSIONS[name]} --hash=sha256:{r['sha256']}\n"
                   for name,r in sorted(wheels.items())).encode()
    lock_pin = hashlib.sha256(lock).hexdigest()
    archive = OUT/f'trackeval-linux-cp312-{lock_pin[:12]}.tar.gz'
    temporary = archive.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz', compresslevel=1) as tar:
        entry = tarfile.TarInfo('requirements.txt')
        entry.size = len(lock)
        tar.addfile(entry, io.BytesIO(lock))
        for row in wheels.values():
            tar.add(row['path'], arcname=row['path'].name, recursive=False)
    pins = {row['path'].name:row['sha256'] for row in wheels.values()}
    pins['requirements.txt'] = lock_pin
    with tarfile.open(temporary, 'r:gz') as tar:
        for member in tar:
            assert member.isfile()
            with tar.extractfile(member) as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest() == pins[member.name]
        assert sorted(tar.getnames()) == sorted(pins)
    temporary.replace(archive)
    result = dict(archive=str(archive), archive_bytes=archive.stat().st_size, archive_sha256=digest(archive),
                  members=pins, versions=VERSIONS, target='CPython 3.12 Linux x86_64')
    write(PACKAGE, result)
    print(PACKAGE, result['archive_bytes'], result['archive_sha256'], flush=True)


def upload():
    from clearml import Task
    from clearml.backend_api.session import Session

    ready = json.loads(PACKAGE.read_bytes())
    path = Path(ready['archive'])
    assert (path.stat().st_size,digest(path)) == (ready['archive_bytes'],ready['archive_sha256'])
    if UPLOAD.exists():
        saved = json.loads(UPLOAD.read_bytes())
        assert saved['sha256'] == ready['archive_sha256'] and saved['state'] == 'uploaded'
        print(saved, flush=True)
        return
    host = Session.get_files_server_host()
    assert urlsplit(host).hostname in {'10.100.34.118','10.100.35.118'}
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Inference',
        task_name='V2V TrackEval offline wheelhouse ' + ready['archive_sha256'][:12],
        reuse_last_task_id=False,output_uri=host,auto_connect_frameworks=False)
    record = dict(task=task.id,key=KEY,sha256=ready['archive_sha256'],bytes=ready['archive_bytes'],state='uploading')
    write(UPLOAD, record)
    print('NATIVE_TRACKEVAL_WHEELHOUSE_UPLOAD_STARTED',task.id,record['bytes'],flush=True)
    assert task.upload_artifact(KEY,path,wait_on_upload=True)
    task.close()
    record['state'] = 'uploaded'
    write(UPLOAD, record)


def verified_asset(client):
    if not UPLOAD.exists():
        return None
    record = json.loads(UPLOAD.read_bytes())
    if record['state'] != 'uploaded':
        return None
    task = client.get_task(record['task'])
    if task['status'] != 'completed':
        return None
    found = asset(task,KEY)
    proof = json.loads(PACKAGE.read_bytes())
    assert (found['sha256'],found['bytes']) == (proof['archive_sha256'],proof['archive_bytes'])
    assert (found['sha256'],found['bytes']) == (record['sha256'],record['bytes'])
    return dict(asset=found,members=proof['members'],versions=proof['versions'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_mutually_exclusive_group(required=True)
    commands.add_argument('--wheels',type=Path)
    commands.add_argument('--upload',action='store_true')
    commands.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if args.wheels:
        package(args.wheels)
    elif args.upload:
        upload()
    else:
        print(verified_asset(CoverageReader()),flush=True)
