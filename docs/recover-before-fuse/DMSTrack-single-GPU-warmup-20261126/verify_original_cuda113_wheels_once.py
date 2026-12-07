"""Single approved member-reader repair. Reuse Torch; never redownload it.

Restore the historical rule: file members (excluding empty directories), exact
RECORD coverage/hash/size, metadata, tags and whole-wheel SHA. No installation.
"""
import base64
import csv
import datetime
import email.parser
import hashlib
import io
import json
import pathlib
import tempfile
import traceback
import unittest
import urllib.request
import warnings
import zipfile

ROOT = pathlib.Path('/run/media/lbin/data/recover-before-fuse/DMSTrack-warmup-memory-20261126')
ASSETS = [
    {'name': 'torch', 'version': '1.12.0+cu113', 'bytes': 1837658577,
     'sha256': '77b89f124e0403659ee034e38b479ec1761ed72bb6d767d4339eeac2db986426',
     'files': 9615, 'uncompressed': 3447431668},
    {'name': 'torchvision', 'version': '0.13.0+cu113', 'bytes': 23393586,
     'sha256': '4eb85dae2f07322f02f7e6bb3aaea0baacd8d28166bbfad6a82aeacac841556a',
     'files': 160, 'uncompressed': 69019701}]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def inspect_members(path, record_name, expected_files, expected_total):
    checked = []
    with zipfile.ZipFile(path) as z:
        items = z.infolist()
        if len({x.filename for x in items}) != len(items):
            raise ValueError('duplicate member')
        files = [x for x in items if not x.is_dir()]
        directories = [x for x in items if x.is_dir()]
        for item in items:
            p = pathlib.PurePosixPath(item.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in item.filename:
                raise ValueError('unsafe member path')
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError('symlink member')
        if any(x.file_size != 0 for x in directories):
            raise ValueError('directory has payload')
        if len(files) != expected_files:
            raise ValueError('file member count differs')
        if sum(x.file_size for x in files) != expected_total:
            raise ValueError('file byte coverage differs')
        if z.getinfo(record_name).file_size > 8 * 1024**2:
            raise ValueError('RECORD size exceeded')
        rows = list(csv.reader(io.StringIO(z.read(record_name).decode())))
        if any(len(row) != 3 for row in rows) or len({row[0] for row in rows}) != len(rows):
            raise ValueError('invalid RECORD rows')
        record = {row[0]: row for row in rows}
        if set(record) != {x.filename for x in files}:
            raise ValueError('RECORD coverage differs')
        for item in files:
            h, size = hashlib.sha256(), 0
            with z.open(item) as handle:
                for block in iter(lambda: handle.read(1024**2), b''):
                    h.update(block)
                    size += len(block)
            if size != item.file_size:
                raise ValueError('member read size differs')
            row = record[item.filename]
            if item.filename == record_name:
                if row[1:] != ['', '']:
                    raise ValueError('RECORD self entry changed')
            else:
                encoded = base64.urlsafe_b64encode(h.digest()).decode().rstrip('=')
                if row[1] != 'sha256=' + encoded or row[2] != str(size):
                    raise ValueError('member RECORD hash/size differs')
            checked.append({'path': item.filename, 'bytes': size, 'sha256': h.hexdigest(),
                            'RECORD_hash_verified': item.filename != record_name})
    return {'all_file_members': checked, 'file_members': len(checked),
            'empty_directories': [x.filename for x in directories],
            'central_directory_entries': len(items), 'uncompressed_bytes': expected_total}


def fixture(path, bad_hash=False, extra=False, directory_payload=False, duplicate=False):
    raw = b'known synthetic payload'
    record_name = 'sample-1.dist-info/RECORD'
    text = io.StringIO()
    writer = csv.writer(text, lineterminator='\n')
    h = hashlib.sha256(b'wrong' if bad_hash else raw).digest()
    writer.writerow(['sample/value.bin', 'sha256=' + base64.urlsafe_b64encode(h).decode().rstrip('='), str(len(raw))])
    writer.writerow([record_name, '', ''])
    record = text.getvalue().encode()
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('sample/', b'x' if directory_payload else b'')
        z.writestr('sample-1.dist-info/', b'')
        z.writestr('sample/value.bin', raw)
        z.writestr(record_name, record)
        if extra:
            z.writestr('unlisted', b'x')
        if duplicate:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                z.writestr('sample/value.bin', raw)
    return record_name, len(raw) + len(record)


class Controls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=str(CONTROL_DIRECTORY))
        self.path = pathlib.Path(self.tmp.name) / 'sample.whl'

    def tearDown(self):
        self.tmp.cleanup()

    def test_directories_excluded_from_file_count(self):
        name, size = fixture(self.path)
        result = inspect_members(self.path, name, 2, size)
        self.assertEqual(result['central_directory_entries'], 4)
        self.assertEqual(result['file_members'], 2)

    def test_wrong_file_count_rejected(self):
        name, size = fixture(self.path)
        with self.assertRaisesRegex(ValueError, 'file member count differs'):
            inspect_members(self.path, name, 3, size)

    def test_nonempty_directory_rejected(self):
        name, size = fixture(self.path, directory_payload=True)
        with self.assertRaisesRegex(ValueError, 'directory has payload'):
            inspect_members(self.path, name, 2, size)

    def test_record_hash_tamper_rejected(self):
        name, size = fixture(self.path, bad_hash=True)
        with self.assertRaisesRegex(ValueError, 'member RECORD hash/size differs'):
            inspect_members(self.path, name, 2, size)

    def test_unlisted_file_rejected(self):
        name, size = fixture(self.path, extra=True)
        with self.assertRaisesRegex(ValueError, 'RECORD coverage differs'):
            inspect_members(self.path, name, 3, size + 1)

    def test_duplicate_rejected(self):
        name, size = fixture(self.path, duplicate=True)
        with self.assertRaisesRegex(ValueError, 'duplicate member'):
            inspect_members(self.path, name, 2, size)


def main():
    import sys
    global CONTROL_DIRECTORY
    if sys.platform != 'linux':
        raise RuntimeError('remote Linux only')
    out = ROOT / 'wheel-member-continuation-v2'
    out.mkdir(mode=0o700)
    CONTROL_DIRECTORY = out / 'synthetic'
    CONTROL_DIRECTORY.mkdir()
    receipt = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'automatic_retry': False, 'installed': False, 'model_executed': False, 'assets': []}
    (out / 'started.json').write_text(json.dumps(receipt, indent=2))
    try:
        with (out / 'controls.log').open('x') as handle:
            result = unittest.TextTestRunner(stream=handle, verbosity=2).run(
                unittest.defaultTestLoader.loadTestsFromTestCase(Controls))
        if not result.wasSuccessful() or result.testsRun != 6:
            raise RuntimeError('six synthetic controls did not pass')
        receipt['six_synthetic_controls_passed'] = True
        for asset in ASSETS:
            filename = asset['name'] + '-' + asset['version'] + '-cp37-cp37m-linux_x86_64.whl'
            if asset['name'] == 'torch':
                path = ROOT / 'original-CUDA113-public-wheels' / filename
                if not path.is_file():
                    raise RuntimeError('already downloaded Torch missing; no redownload')
            else:
                path = out / filename
                url = 'https://download.pytorch.org/whl/cu113/' + filename.replace('+', '%2B')
                size = 0
                with urllib.request.urlopen(url, timeout=60) as response, path.open('xb') as handle:
                    for chunk in iter(lambda: response.read1(65536), b''):
                        size += len(chunk)
                        if size > asset['bytes']:
                            raise RuntimeError('Torchvision exceeds frozen size')
                        handle.write(chunk)
            if path.stat().st_size != asset['bytes'] or sha(path) != asset['sha256']:
                raise RuntimeError('whole frozen wheel SHA or size differs')
            record_name = asset['name'] + '-' + asset['version'] + '.dist-info/RECORD'
            members = inspect_members(path, record_name, asset['files'], asset['uncompressed'])
            with zipfile.ZipFile(path) as z:
                prefix = asset['name'] + '-' + asset['version'] + '.dist-info/'
                meta = email.parser.Parser().parsestr(z.read(prefix + 'METADATA').decode())
                if meta['Name'].lower() != asset['name'] or meta['Version'] != asset['version']:
                    raise RuntimeError('package metadata differs')
                if 'Tag: cp37-cp37m-linux_x86_64' not in z.read(prefix + 'WHEEL').decode():
                    raise RuntimeError('frozen wheel tag differs')
            if sha(path) != asset['sha256']:
                raise RuntimeError('wheel changed during readback')
            manifest = out / (asset['name'] + '-all-members.json')
            manifest.write_text(json.dumps(members, indent=2))
            receipt['assets'].append(dict(asset, path=str(path), all_RECORD_hashes_passed=True,
                member_manifest_sha256=sha(manifest), central_directory_entries=members['central_directory_entries'],
                directory_count=len(members['empty_directories'])))
            (out / 'progress.json').write_text(json.dumps(receipt, indent=2))
        receipt['status'] = 'both_frozen_wheels_and_9775_file_members_passed'
    except BaseException as error:
        receipt.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error))
        (out / 'failure.txt').write_text(traceback.format_exc())
    finally:
        receipt['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (out / 'result.json').write_text(json.dumps(receipt, indent=2))
        (out / 'result.sha256').write_text(sha(out / 'result.json') + '\n')
        print(json.dumps(receipt, indent=2))
    return 0 if receipt['status'] == 'both_frozen_wheels_and_9775_file_members_passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
