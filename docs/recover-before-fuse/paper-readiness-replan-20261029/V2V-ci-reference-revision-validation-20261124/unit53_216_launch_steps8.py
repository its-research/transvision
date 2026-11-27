"""Launch unit 53 in the existing frozen, network-isolated 216 runtime."""
import os
from pathlib import Path
import socket
import subprocess

ROOT = Path(__file__).resolve().parent
FS = ROOT.parent / 'teacher2027-independent/runtime-admission/unpack-e5b249d9-first/bundle/rootfs'


def launch():
    inputs = ROOT.parent / 'V2V-unit53-ci-216-20261126' / 'inputs'
    assert (inputs / 'stage.json').is_file()
    for name in ('cache', 'result'):
        (ROOT / name).mkdir(mode=0o700)
    command = ['bwrap', '--unshare-all', '--die-with-parent']
    for item in sorted(FS.iterdir()):
        if item.name in {'dev', 'proc', 'tmp', 'run', 'Volumes', 'result', 'inputs', 'clearml_agent_cache'}:
            continue
        command += (['--symlink', os.readlink(item), '/' + item.name] if item.is_symlink()
                    else ['--ro-bind', str(item), '/' + item.name])
    command += [
        '--ro-bind', str(inputs), '/inputs', '--bind', str(ROOT / 'cache'), '/clearml_agent_cache',
        '--bind', str(ROOT / 'result'), '/result', '--dev', '/dev', '--proc', '/proc',
        '--tmpfs', '/tmp', '--tmpfs', '/run', '--remount-ro', '/', '--clearenv',
    ]
    env = dict(PATH='/usr/bin:/bin', HOME='/tmp', CLEARML_WORKER_ID='ssh216:' + socket.gethostname(),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    for key, value in env.items():
        command += ['--setenv', key, value]
    command += ['--chdir', '/result', '/usr/bin/python3.12', '-Bu', '/inputs/unit53_216_run_steps8.py',
                env['CLEARML_WORKER_ID']]
    with (ROOT / 'result/console.log').open('xb') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    launch()
