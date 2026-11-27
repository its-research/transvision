"""Launch one isolated 216 strict join against the existing frozen rootfs."""
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FS = ROOT.parent / 'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'
AUTH = Path('/Volumes/Data/test/recover-before-fuse')
CONTROL_DB = ROOT.parent / 'V2V-unit77/unit0-historical-source-once/sequence-0.sqlite'
CONTROL_RELATIVE = Path('V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/nominal-path-fix/collected-20261026T102258/complete-unit-0000/replay/sequence-0.sqlite')


def launch(unit):
    assert unit in (24, 33) and CONTROL_DB.is_file()
    work = ROOT / f'unit{unit}'
    work.mkdir(mode=0o700)
    for name in ('authority', 'cache', 'result'):
        (work / name).mkdir(mode=0o700)
    (work / 'authority' / CONTROL_RELATIVE.parent).mkdir(parents=True)
    command = ['bwrap', '--unshare-all', '--die-with-parent']
    for item in sorted(FS.iterdir()):
        if item.name in {'dev', 'proc', 'tmp', 'run', 'Volumes', 'result', 'inputs', 'clearml_agent_cache'}:
            continue
        command += (['--symlink', os.readlink(item), '/' + item.name] if item.is_symlink()
                    else ['--ro-bind', str(item), '/' + item.name])
    command += [
        '--dir', str(AUTH), '--bind', str(work / 'authority'), str(AUTH),
        '--ro-bind', str(CONTROL_DB), str(AUTH / CONTROL_RELATIVE),
        '--ro-bind', str(ROOT / 'inputs'), '/inputs',
        '--bind', str(work / 'cache'), '/clearml_agent_cache',
        '--bind', str(work / 'result'), '/result',
        '--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp', '--tmpfs', '/run',
        '--remount-ro', '/', '--clearenv',
    ]
    for key, value in dict(PATH='/usr/bin:/bin', HOME='/tmp', CUDA_VISIBLE_DEVICES='',
                           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1').items():
        command += ['--setenv', key, value]
    command += ['--chdir', '/result', '/usr/bin/python3.12', '-Bu',
                '/inputs/join_216_run.py', str(unit), socket.gethostname()]
    with (work / 'console.log').open('xb') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    launch(int(sys.argv[1]))
