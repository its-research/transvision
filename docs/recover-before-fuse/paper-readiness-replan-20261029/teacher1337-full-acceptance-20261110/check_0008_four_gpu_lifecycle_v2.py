"""Synthetic namespace, true child exits, and complete small-output archive."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import tarfile


def main():
    assert sys.platform == 'linux' and os.geteuid() == 0
    entry = Path('/controls/sequence0008_four_gpu_entry_v2.py')
    spec = importlib.util.spec_from_file_location('prepared0008_lifecycle_only',entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = Path('/test')
    source = root/'synthetic-input'
    source.mkdir()
    (source/'value.txt').write_bytes(b'original synthetic input\n')
    linked = root/'synthetic-logical-input'
    module.hardlink_tree(source,linked)
    assert (source/'value.txt').stat().st_ino == (linked/'value.txt').stat().st_ino
    assert module.freeze_inputs([source,linked]) == 2
    assert source.stat().st_mode & 0o777 == 0o555
    assert (source/'value.txt').stat().st_mode & 0o777 == 0o444
    child = root/'synthetic_child.py'
    child.write_text('''from pathlib import Path
import json,os,socket,sys
assert os.getuid()==65534
path=Path('/test/synthetic-logical-input/value.txt')
assert path.read_bytes()==b'original synthetic input\\n'
try:
    with path.open('ab') as stream:stream.write(b'forbidden')
except PermissionError:pass
else:raise AssertionError('input mutation permitted')
try:socket.socket(socket.AF_INET,socket.SOCK_STREAM)
except PermissionError:pass
else:raise AssertionError('network socket permitted')
code=int(sys.argv[1])
with Path('/output/synthetic-child-'+str(code)+'.json').open('x') as stream:
    json.dump({'uid':os.getuid(),'requested_exit':code,'real_teacher_payload_opened':False},stream)
sys.exit(code)
''')
    child.chmod(0o444)
    output = Path('/output')
    output.chmod(0o755)
    os.chown(output,65534,65534)
    (output/'tmp').mkdir()
    os.chown(output/'tmp',65534,65534)
    passed = module.restricted_run(Path('/controls'),[str(child),'0'],'synthetic-success')
    assert passed['actual_child_exit_code'] == 0
    rejected = False
    try:
        module.restricted_run(Path('/controls'),[str(child),'23'],'synthetic-exit23')
    except AssertionError:
        rejected = True
    assert rejected
    failure = json.loads((output/'synthetic-exit23-terminal.json').read_bytes())
    assert failure['actual_child_exit_code'] == 23 and failure['restrictions_parse_error'] is None
    assert (source/'value.txt').read_bytes() == b'original synthetic input\n'
    base = root/'archive'
    base.mkdir()
    archive,manifest = module.archive_output(base,output)
    expected = json.loads(manifest.read_bytes())
    assert archive.stat().st_size == expected['archive_bytes'] and module.sha(archive) == expected['archive_SHA256']
    observed = {}
    with tarfile.open(archive,'r:') as tar:
        for item in tar:
            assert item.isfile() and item.name not in observed
            raw = tar.extractfile(item).read()
            observed[item.name] = dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    assert observed == expected['members']
    assert 'synthetic-exit23-terminal.json' in observed
    print(json.dumps(dict(passed=True,entry_SHA256=module.sha(entry),
          logical_hardlink_identity_and_immutable_mode_verified=True,
          actual_success_child_exit_code=0,actual_rejected_child_exit_code=23,
          complete_archive_and_every_member_SHA_verified=True,archived_files=len(observed),
          original_synthetic_input_preserved=True,real_teacher_payload_opened=False,
          numerical_oracle_called=False,new_Task_created=False)))


if __name__ == '__main__':
    main()
