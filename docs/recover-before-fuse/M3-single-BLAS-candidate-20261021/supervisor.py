"""One explicitly authorized attempt only. Never retries or removes artifacts."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    here = Path(__file__).resolve().parent
    plan_path = here / 'launch.json'
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    if plan['automatic_retry'] is not False:
        raise ValueError('automatic retry forbidden')
    for name, expected in plan['candidate_source_sha256'].items():
        if hashlib.sha256((here / name).read_bytes()).hexdigest() != expected:
            raise ValueError('candidate changed: ' + name)
    if Path(plan['command'][2]).resolve() != here / 'run_M3_2027_preserved_plan_candidate.py':
        raise ValueError('command entry does not match staged candidate')
    if plan['command'][-2:] != ['--output', plan['output']]:
        raise ValueError('output binding differs')
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    env.pop('NPY_DISABLE_CPU_FEATURES', None)
    # Exclusive creation ensures a second invocation cannot start another run.
    write_new(here / 'supervisor-start.json', dict(
        pid=os.getpid(), started_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        launch_sha256=hashlib.sha256(plan_bytes).hexdigest(),
        supervisor_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    with (here / 'producer.log').open('xb') as log:
        process = subprocess.Popen(plan['command'], stdout=log, stderr=subprocess.STDOUT, env=env)
        write_new(here / 'producer-pid.json', {'pid': process.pid})
        rc = process.wait()
    write_new(here / 'producer-exit.json', dict(exit_code=rc,
        ended_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    if rc != 0:
        return rc
    with (here / 'verification.log').open('xb') as log:
        rc = subprocess.call([sys.executable, str(here / 'verify_M3_2027_preserved_plan_candidate.py'),
                              '--root', plan['output'], '--report', str(here / 'strict-byte-verification.json')],
                             stdout=log, stderr=subprocess.STDOUT, env=env)
    write_new(here / 'verification-exit.json', dict(exit_code=rc,
        ended_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return rc


if __name__ == '__main__':
    sys.exit(main())
