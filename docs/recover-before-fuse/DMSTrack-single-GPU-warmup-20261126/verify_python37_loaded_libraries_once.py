"""Read-only repair of the libbz2 dynamic-library assumption.

Reuse the successful original interpreter output; do not execute it again.
Bind the statically linked _bz2 extension to the exact official package bytes.
"""
import datetime
import hashlib
import json
import pathlib
import sys
import tarfile
import traceback

ROOT = pathlib.Path('/run/media/lbin/data/recover-before-fuse/DMSTrack-warmup-memory-20261126')
PRIOR = ROOT / 'python37-runtime-load-admission-v1'
BINDINGS = {
    'result.json': '857f4dbb3c9e9ce95346ae2f6393c434f0161ca0b1524b85b5b6b21990e5277e',
    'stdout.json': '3052c8367d0e7f18e867a558fd338fbb91c5dd8d456715247ca145d25d1282ea',
    'read-only-library-mapping-analysis.json': 'c2417cfc1051a9fdd9cb7c1d2f8310b4f63cbe2ddf2f184996ae86f7f45c9199',
}
PYTHON_PACKAGE_SHA = 'e151c370b49bc7b8970ada28d3094bab8c4b0be0a8a0771e6de19f414bd258a6'
PYTHON_BINARY_SHA = '86218f1fea98925ca342227fbcc314c0a71e44ef79edb9c5f5be92e18ea55c0f'
BZ2_MODULE_SHA = 'b2fcc84fba310981e71db0d4ff069c69c6f2a4b7f2aead9371dfb1c3c42d181d'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def bound_json(name):
    path = PRIOR / name
    if sha(path) != BINDINGS[name]:
        raise ValueError('prior evidence changed: ' + name)
    return json.loads(path.read_text())


def verify_member(archive_path, member_name, installed_path):
    with tarfile.open(archive_path, 'r:bz2') as archive:
        member = archive.getmember(member_name)
        if not member.isfile():
            raise ValueError('expected regular original member')
        with archive.extractfile(member) as handle:
            h = hashlib.sha256()
            size = 0
            for block in iter(lambda: handle.read(1024**2), b''):
                size += len(block)
                h.update(block)
    digest = sha(installed_path)
    if size != member.size or installed_path.stat().st_size != size or digest != h.hexdigest():
        raise ValueError('installed library does not match original package')
    return {'path': str(installed_path), 'member': member_name, 'bytes': size, 'sha256': digest}


def main():
    if sys.platform != 'linux':
        raise RuntimeError('remote Linux only')
    out = ROOT / 'python37-library-postcheck-v2'
    out.mkdir(mode=0o700)
    result = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'interpreter_reexecuted': False, 'model_executed': False,
              'GPU_called': False, 'automatic_retry': False,
              'original_failure_preserved': True, 'dynamic_libraries': []}
    (out / 'started.json').write_text(json.dumps(result, indent=2))
    try:
        prior = bound_json('result.json')
        loaded = bound_json('stdout.json')
        analysis = bound_json('read-only-library-mapping-analysis.json')
        if prior['child_exit_code'] != 0 or prior['error'] != 'unbound core library: libbz2.so':
            raise ValueError('unexpected original failure')
        prefix = ROOT / 'python37-recovery/prefix-restoration-v2/payload'
        if sha(prefix / 'bin/python3.7') != PYTHON_BINARY_SHA:
            raise ValueError('interpreter SHA changed')
        if loaded['python'] != '3.7.16 (default, Jan 17 2023, 22:20:44) \n[GCC 11.2.0]':
            raise ValueError('original Python build differs')
        if loaded['prefix'] != str(prefix) or loaded['model_executed'] or loaded['GPU_called']:
            raise ValueError('unexpected original load scope')
        package = ROOT / 'python37-recovery/python-package-admission/python-3.7.16-h7a1cb2a_0.tar.bz2'
        if sha(package) != PYTHON_PACKAGE_SHA:
            raise ValueError('official Python package changed')
        bz2_module = prefix / 'lib/python3.7/lib-dynload/_bz2.cpython-37m-x86_64-linux-gnu.so'
        bz2 = verify_member(package, str(bz2_module.relative_to(prefix)), bz2_module)
        if bz2['sha256'] != BZ2_MODULE_SHA or str(bz2_module) not in loaded['shared_library_paths']:
            raise ValueError('original loaded _bz2 identity differs')
        elf = [x for x in analysis['read_only_ELF_analysis'] if x['module'] == str(bz2_module)]
        if len(elf) != 1 or elf[0]['sha256'] != BZ2_MODULE_SHA:
            raise ValueError('ELF evidence does not bind original _bz2')
        needed = [x for x in elf[0]['NEEDED_and_paths'] if '(NEEDED)' in x]
        if len(needed) != 1 or 'Shared library: [libc.so.6]' not in needed[0]:
            raise ValueError('unexpected _bz2 dynamic dependency')
        result['original_bz2_extension'] = dict(bz2, requires_dynamic_libbz2=False)
        libs = json.loads((ROOT / 'python37-recovery/base-libraries-continuation-v2/result.json').read_text())
        if libs['status'] != 'twelve_declared_recipe_libraries_restored' or len(libs['packages']) != 12:
            raise ValueError('base-library restoration incomplete')
        packages = {p['name']: p for p in libs['packages']}
        for soname, package_name in [('libssl.so.1.1', 'openssl'), ('libcrypto.so.1.1', 'openssl'),
                                     ('libsqlite3.so', 'sqlite'), ('libz.so', 'zlib'),
                                     ('liblzma.so', 'xz'), ('libffi.so', 'libffi')]:
            paths = [pathlib.Path(x) for x in loaded['shared_library_paths'] if soname in pathlib.Path(x).name]
            if len(paths) != 1:
                raise ValueError('missing or ambiguous dynamic library: ' + soname)
            entry = packages[package_name]
            payload = pathlib.Path(entry['payload'])
            member = str(paths[0].relative_to(payload))
            archive = payload.parent / pathlib.PurePosixPath(entry['url']).name
            if archive.stat().st_size != entry['bytes'] or sha(archive) != entry['sha256']:
                raise ValueError('original base-library archive changed')
            result['dynamic_libraries'].append(verify_member(archive, member, paths[0]))
        result.update(status='original_python_core_loading_and_library_sources_passed',
                      source_evidence_sha256=BINDINGS,
                      remaining_scope='pip dependencies, Torch imports, inputs and warmup not qualified')
    except BaseException as error:
        result.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error))
        (out / 'failure.txt').write_text(traceback.format_exc())
    finally:
        result['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        (out / 'result.json').write_text(json.dumps(result, indent=2))
        (out / 'result.sha256').write_text(sha(out / 'result.json') + '\n')
        print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'original_python_core_loading_and_library_sources_passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
