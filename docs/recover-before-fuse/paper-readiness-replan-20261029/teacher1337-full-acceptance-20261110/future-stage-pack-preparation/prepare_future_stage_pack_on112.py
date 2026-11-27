"""Retarget the already controlled exact-byte packer; preserve its full receive logic."""
from pathlib import Path
import ast
import datetime
import hashlib
import json
import shutil
import subprocess
import sys

ROOT = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
OUT = ROOT / 'future-stage-pack-preparation'
PAYLOAD = Path('/dev/shm/rbf1337-future-stage-packages-20261110')
EXPECTED = {
    '0041': ('5b619c9c806ae6ae4c08c777a5d808757170d516277ba3c8508c7299c023812a', 19, 407093481),
    '0093': ('1ded4da605e4e831250b181c7896e3720e7b7a9c0bb325cff16e6257aa45a59f', 19, 614513598),
    '0062': ('27c23475d90efbb48cafb97d4c098d1faf78d89fe5d2ee1a4083ddc02656bde0', 19, 554274518),
    '0005': ('862c81326eb9c5edaeafa73002feca54bb232075d2eab8d2b6cddac1be9d5214', 19, 722591896),
    '0004': ('dce114e1b8ae9f031bfca01e5d184cf23a99a50ab6b443d8f8fd672fac2e3d16', 19, 757221261),
    '0082': ('8893c79da3eff0872c53d0c8772195e67bb4b1c9a79e6668b8223ba75f6ac2b8', 23, 420003975),
    '0068': ('737b9a7b32fd44def307ca1b745ad70c673e6fb74b4910631e1f44a60f28e9aa', 23, 405933743)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    original = (OUT / 'pack_0008_stream_once.original.py').read_text()
    controls = (OUT / 'check_0008_stream_pack.original.py').read_text()
    assert not (OUT / 'preparation.json').exists()
    assert shutil.disk_usage(ROOT).free > 8 * 1024**3 + 32 * 1024**2
    PAYLOAD.mkdir(exist_ok=False)
    assert shutil.disk_usage(PAYLOAD).free > sum(v[2] for v in EXPECTED.values()) + 8 * 1024**3 + 64 * 1024**2
    reports = []
    for sid, (pinned, count, total) in EXPECTED.items():
        manifest_path = OUT / ('manifest-' + sid + '.json')
        prep = json.loads((OUT / ('complete-preparation-' + sid + '.json')).read_bytes())
        pin = prep['manifest']['sha256']
        assert pin == pinned
        assert sha(manifest_path) == pin
        manifest = json.loads(manifest_path.read_bytes())
        assert manifest['sequence'] == sid and manifest['seed'] == 1337
        assert len(manifest['files']) == count and manifest['total_bytes'] == total
        text = original
        replacements = [
            ("Path('/home/lbin/rbf0008-original-metadata-preparation-20261109/manifest.original.json')", repr(str(manifest_path))),
            ("'3d60a6ea32b8c5ec771fa080d8a6a5f2da53c10e2867a959e18e74bf9f3de685'", repr(pin)),
            ('TOTAL = 578150347', 'TOTAL = ' + str(total)),
            ("Path('/home/lbin/rbf0008-A100-package-preparation-20261109')", repr(str(PAYLOAD))),
            ("== '0008'", "== '" + sid + "'"),
            ('len(files) == 19', 'len(files) == ' + str(count)),
            ("'sequence0008-original-payload.tar'", "'sequence" + sid + "-original-payload.tar'")]
        # Only deployment constants, sequence identity, and manifest coverage differ.
        for old, new in replacements:
            assert text.count(old) == 1
            text = text.replace(old, new)
        text = text.replace('MANIFEST = ' + repr(str(manifest_path)), 'MANIFEST = Path(' + repr(str(manifest_path)) + ')')
        text = text.replace('OUTPUT_PARENT = ' + repr(str(PAYLOAD)), 'OUTPUT_PARENT = Path(' + repr(str(PAYLOAD)) + ')')
        restored = text.replace('MANIFEST = Path(' + repr(str(manifest_path)) + ')', 'MANIFEST = ' + repr(str(manifest_path)))
        restored = restored.replace('OUTPUT_PARENT = Path(' + repr(str(PAYLOAD)) + ')', 'OUTPUT_PARENT = ' + repr(str(PAYLOAD)))
        for old, new in reversed(replacements):
            restored = restored.replace(new, old, 1)
        assert restored == original
        compile(text, 'pack_' + sid, 'exec')
        path = OUT / ('pack_' + sid + '_once.py')
        with path.open('x') as stream:
            stream.write(text)
        check = controls.replace('import pack_0008_stream_once as receiver', 'import pack_' + sid + '_once as receiver')
        check = check.replace("sequence='0008'", "sequence='" + sid + "'")
        check = check.replace("'sequence0008-original-payload.tar'", "'sequence" + sid + "-original-payload.tar'")
        if count == 23:
            check = check.replace("[b'test'] * 14", "[b'test'] * 18")
            check = check.replace("['saved_members_full_SHA'], 20", "['saved_members_full_SHA'], 24")
            check = check.replace("['verified_original_files']), 19", "['verified_original_files']), 23")
        control_path = OUT / ('check_' + sid + '_pack.py')
        with control_path.open('x') as stream:
            stream.write(check)
        actual = subprocess.run([sys.executable, '-B', str(control_path)], capture_output=True, text=True,
                                env=dict(__import__('os').environ, PYTHONDONTWRITEBYTECODE='1'))
        (OUT / ('controls-' + sid + '.stdout.log')).write_text(actual.stdout)
        (OUT / ('controls-' + sid + '.stderr.log')).write_text(actual.stderr)
        assert actual.returncode == 0, actual.stderr
        reports.append({'sequence': sid, 'manifest_SHA256': pin, 'original_manifest_preserved': True,
            'receiver_SHA256': sha(path), 'source_reversal_exact': True, 'files': count, 'bytes': total,
            'synthetic_controls_exit_code': actual.returncode, 'real_payload_read': False})
    save(OUT / 'preparation.json', {'at': datetime.datetime.now().astimezone().isoformat(),
        'original_receiver_SHA256': sha(OUT / 'pack_0008_stream_once.original.py'),
        'original_controls_SHA256': sha(OUT / 'check_0008_stream_pack.original.py'),
        'receivers': reports, 'Mac_SHA_or_numeric_computation': False,
        'Task_created': False, 'actual_stage_transfer_started': False})
    print(json.dumps({'prepared_sequences': list(EXPECTED), 'synthetic_receivers_passed': len(reports),
        'real_payload_read': False, 'Task_created': False}))


if __name__ == '__main__':
    main()
