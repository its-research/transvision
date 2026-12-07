"""Package the portable Linux evaluator and hash-locked offline wheels for worker admission."""
import argparse
from email import policy
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile

from collect_native_clearml import OUT
from audit_native_baseline_inputs import ROOT
from read_native_metric_receipt import digest

HISTORICAL = OUT.parent / 'historical/live-audit-20260926'
PREPARATION = HISTORICAL / 'linux-evaluator-preparation-source-v1.tar.gz'
PREPARATION_SHA = '621d25957d157aeaf13d14933b032c88db13745fefdfb3ab756f45e407ef93b9'
LOCK_NAME = 'requirements-evaluation-linux-x86_64-py310.candidate.lock'
LOCK_SHA = 'b0a15912b29c67a857a95617cae54ec3906f1da34eb84e8e817c697b02ae699c'

LAUNCHER = f"""#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
unset PYTHONPATH PYTHONHOME PIP_INDEX_URL PIP_EXTRA_INDEX_URL
export PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_CONFIG_FILE=/dev/null
export PIP_FIND_LINKS="$here/wheels"
exec "$here/python/bin/python3.10" "$here/selftest/prepare_linux_evaluator_runtime_v1.py" \
    --source "$here/selftest" --lock "$here/selftest/{LOCK_NAME}" \
    --lock-sha256 "{LOCK_SHA}" --output "$1"
"""


def canonical_name(value):
    return re.sub(r'[-_.]+', '-', value).lower()


def wheel_inventory(directory, lock):
    packages = {}
    for line in lock.decode().splitlines():
        match = re.match(r'^([\w.-]+)==([\w.]+)', line)
        if match:
            name, version = match.groups()
            key = canonical_name(name), version
            assert key not in packages
            packages[key] = set()
        if pin := re.search(r'--hash=sha256:([\da-f]{64})', line):
            packages[key].add(pin[1])
    assert len(packages) == 50 and all(packages.values())
    pinned = {}
    for path in sorted(directory.glob('*.whl')):
        with ZipFile(path) as wheel:
            name, = (name for name in wheel.namelist() if name.endswith('.dist-info/METADATA'))
            meta = BytesParser(policy=policy.default).parsebytes(wheel.read(name))
        key = canonical_name(meta['Name']), meta['Version']
        sha = digest(path)
        assert sha in packages.pop(key), path.name
        pinned[path.name] = sha
    assert not packages, sorted(packages)
    return pinned


def main(interpreter, wheelhouse):
    assert digest(PREPARATION) == PREPARATION_SHA
    with tarfile.open(PREPARATION, 'r:gz') as source:
        members = {m.name: source.extractfile(m).read() for m in source if m.isfile()}
    assert len(members) == 6 and hashlib.sha256(members[LOCK_NAME]).hexdigest() == LOCK_SHA
    wheels = wheel_inventory(wheelhouse, members[LOCK_NAME])

    interpreter = interpreter.resolve()
    executable = interpreter / 'bin/python3.10'
    with executable.open('rb') as stream:
        header = stream.read(20)
    assert header[:6] == b'\x7fELF\x02\x01' and int.from_bytes(header[18:20], 'little') == 62
    assert (interpreter / 'lib/python3.10/ensurepip/_bundled').is_dir()
    for link in filter(Path.is_symlink, interpreter.rglob('*')):
        assert not link.readlink().is_absolute() and link.resolve(strict=True).is_relative_to(interpreter)

    executable_sha = digest(executable)
    target = OUT / f'v2v-linux-evaluator-cp310-{executable_sha[:12]}-{LOCK_SHA[:12]}.tar.gz'
    partial = target.with_suffix('.partial')
    with tarfile.open(partial, 'w:gz', compresslevel=1) as archive:
        archive.add(interpreter, 'python')
        for name in wheels:
            archive.add(wheelhouse / name, 'wheels/' + name)
        members = {'selftest/' + name: raw for name, raw in members.items()}
        members['qualify.sh'] = LAUNCHER.encode()
        for name, raw in members.items():
            entry = tarfile.TarInfo(name)
            entry.mode = 0o755 if name == 'qualify.sh' else 0o644
            entry.size = len(raw)
            archive.addfile(entry, io.BytesIO(raw))

    checks = {'wheels/' + name: pin for name, pin in wheels.items()}
    checks.update({name: hashlib.sha256(raw).hexdigest() for name, raw in members.items()})
    checks['python/bin/python3.10'] = executable_sha
    with tarfile.open(partial, 'r|gz') as archive:
        for member in archive:
            if member.name in checks:
                assert member.isfile()
                with archive.extractfile(member) as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == checks.pop(member.name)
    assert not checks
    partial.replace(target)
    output = ROOT / 'native-resource-linux-evaluator-package.json'
    proof = dict(kind='v2v_resource_linux_evaluator_package_v1', target_platform='Linux x86_64',
        python='3.10.19', executable_sha256=executable_sha, lock_sha256=LOCK_SHA,
        historical_preparation_source_sha256=PREPARATION_SHA, wheel_count=len(wheels), wheel_sha256=wheels,
        archive=str(target), archive_sha256=digest(target), archive_bytes=target.stat().st_size,
        target_runtime_executed=False)
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(proof, indent=2) + '\n')
    pending.replace(output)
    print(output, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('interpreter', type=Path)
    cli.add_argument('wheelhouse', type=Path)
    arg = cli.parse_args()
    main(arg.interpreter, arg.wheelhouse)
