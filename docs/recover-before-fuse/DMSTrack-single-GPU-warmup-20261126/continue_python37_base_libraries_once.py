"""Single authorized continuation after the Tk metadata timeout; remote only.

Reuse eight verified packages. Fetch Tk once, then the three not-yet-attempted
packages. Preserve old failure, new partial metadata, archives, and terminal.
"""
import datetime
import hashlib
import json
import os
import pathlib
import sys
import tarfile
import traceback
import urllib.request

ROOT = pathlib.Path('/run/media/lbin/data/recover-before-fuse/DMSTrack-warmup-memory-20261126/python37-recovery')
PRIOR_SHA = 'ff8f591843ba1c31701f5005576f59e220a6110c03a8292830a886178868997d'
REMAINING = [('tk', '8.6.12', 'h1ccaba5_0'), ('xz', '5.2.10', 'h5eee18b_0'),
             ('zlib', '1.2.13', 'h5eee18b_0'), ('bzip2', '1.0.8', 'h7b6447c_0')]


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for data in iter(lambda: handle.read(1024**2), b''):
            value.update(data)
    return value.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fetch_once(url, destination, bound, receipt):
    total = 0
    with urllib.request.urlopen(url, timeout=60) as response, destination.open('xb') as handle:
        while True:
            chunk = response.read1(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > bound:
                raise RuntimeError('declared response size bound exceeded')
            handle.write(chunk)
        handle.flush()
        os.fsync(handle.fileno())
    return total


def main():
    if sys.platform != 'linux':
        raise RuntimeError('remote Linux required')
    out = ROOT / 'base-libraries-continuation-v2'
    out.mkdir(mode=0o700)
    receipt = {'started_at_utc': now(), 'automatic_retry': False,
               'interpreter_executed': False, 'model_executed': False,
               'packages': [], 'old_attempt_preserved': True,
               'metadata_read_timeout_seconds': 60,
               'library_selection_not_proof_of_old112_installed_identity': True}
    (out / 'started.json').write_text(json.dumps(receipt, indent=2))
    try:
        prior_path = ROOT / 'base-libraries/result.json'
        if sha(prior_path) != PRIOR_SHA:
            raise RuntimeError('prior terminal receipt changed')
        prior = json.loads(prior_path.read_text())
        expected = ['libffi', 'libgcc-ng', 'libgomp', 'libstdcxx-ng',
                    'ncurses', 'openssl', 'readline', 'sqlite']
        if prior['status'] != 'failed_no_retry' or [p['name'] for p in prior['packages']] != expected:
            raise RuntimeError('unexpected predecessor coverage')
        for package in prior['packages']:
            payload = pathlib.Path(package['payload'])
            archive = payload.parent / pathlib.PurePosixPath(package['url']).name
            if archive.stat().st_size != package['bytes'] or sha(archive) != package['sha256']:
                raise RuntimeError('previously qualified package changed')
            receipt['packages'].append(package)
        for name, version, build in REMAINING:
            stage = out / (name + '-' + version + '-' + build)
            stage.mkdir()
            receipt['current_package'] = name
            (out / 'progress.json').write_text(json.dumps(receipt, indent=2))
            metadata = stage / 'official-metadata.json'
            fetch_once('https://api.anaconda.org/release/anaconda/' + name + '/' + version,
                       metadata, 4 * 1024**2, receipt)
            wanted = 'linux-64/' + name + '-' + version + '-' + build + '.tar.bz2'
            candidates = [x for x in json.loads(metadata.read_text())['distributions']
                          if x['basename'] == wanted]
            if len(candidates) != 1:
                raise RuntimeError('unique original recipe build absent')
            package = candidates[0]
            if package['size'] > 64 * 1024**2:
                raise RuntimeError('library exceeds declared download admission')
            archive_path = stage / pathlib.PurePosixPath(wanted).name
            url = 'https://repo.anaconda.com/pkgs/main/' + wanted
            size = fetch_once(url, archive_path, package['size'], receipt)
            digest = sha(archive_path)
            if size != package['size'] or digest != package['sha256']:
                raise RuntimeError('official archive size or SHA mismatch')
            payload = stage / 'payload'
            payload.mkdir()
            with tarfile.open(archive_path, 'r:bz2') as archive:
                members = archive.getmembers()
                if len(members) > 20000 or sum(m.size for m in members) > 512 * 1024**2:
                    raise RuntimeError('archive member size/count exceeded')
                if len({m.name for m in members}) != len(members):
                    raise RuntimeError('duplicate archive member')
                for m in members:
                    path = pathlib.PurePosixPath(m.name)
                    if path.is_absolute() or '..' in path.parts or not (m.isfile() or m.isdir() or m.issym() or m.islnk()):
                        raise RuntimeError('unsafe library member')
                archive.extractall(payload, filter='data')
            receipt['packages'].append({'name': name, 'version': version, 'build': build,
                'url': url, 'bytes': size, 'sha256': digest, 'payload': str(payload), 'members': len(members)})
        receipt['status'] = 'twelve_declared_recipe_libraries_restored'
    except BaseException as error:
        receipt.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error))
        (out / 'failure.txt').write_text(traceback.format_exc())
    finally:
        receipt['finished_at_utc'] = now()
        (out / 'result.json').write_text(json.dumps(receipt, indent=2))
        (out / 'result.sha256').write_text(sha(out / 'result.json') + '\n')
        print(json.dumps(receipt, indent=2))
    return 0 if receipt['status'] == 'twelve_declared_recipe_libraries_restored' else 1


if __name__ == '__main__':
    raise SystemExit(main())
