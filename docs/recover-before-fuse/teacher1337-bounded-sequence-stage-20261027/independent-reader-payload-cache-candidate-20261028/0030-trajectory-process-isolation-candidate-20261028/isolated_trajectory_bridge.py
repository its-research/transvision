"""Execute the unchanged, complete trajectory oracle in one fresh interpreter.

This is orchestration only. It does not admit input data or claim acceptance.
The original driver performs all six checks and all cross-oracle assertions.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PROGRESS = 'RBF_TRAJECTORY_PROGRESS='


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class IsolatedTrajectory:
    def __init__(self, module, *, database, database_sha, contract_path,
                 contract_sha, manifest_sha, worker_path, worker_sha, output):
        self.module = module
        self.database = Path(database).absolute()
        self.database_sha = database_sha
        self.contract_path = Path(contract_path).absolute()
        self.contract_sha = contract_sha
        self.manifest_sha = manifest_sha
        self.worker_path = Path(worker_path).absolute()
        self.worker_sha = worker_sha
        self.output = Path(output).absolute()
        self.calls = 0
        self.completed = False
        self.child_open_count = 0
        self._original = None
        if sha(self.worker_path) != worker_sha:
            raise ValueError('trajectory worker source SHA differs')
        if sha(self.contract_path) != contract_sha:
            raise ValueError('trajectory contract SHA differs')
        if not self.output.is_dir():
            raise ValueError('trajectory output directory is absent')

    @contextmanager
    def install(self):
        if self._original is not None or self.calls:
            raise ValueError('trajectory bridge may be installed once')
        original = self.module.verify_database
        if not callable(original):
            raise ValueError('original trajectory verifier is unavailable')
        self._original = original
        self.module.verify_database = self
        try:
            yield self
        finally:
            self.module.verify_database = original
            self._original = None

    def __call__(self, path, expected_sha256, progress=lambda value: None):
        if self.calls or self._original is None:
            raise ValueError('trajectory worker may execute exactly once inside its context')
        self.calls = 1
        if Path(path).absolute() != self.database or expected_sha256 != self.database_sha:
            raise ValueError('trajectory verifier database binding differs')
        if sha(self.worker_path) != self.worker_sha or sha(self.contract_path) != self.contract_sha:
            raise ValueError('trajectory execution source identity changed')
        result_path = self.output / 'trajectory-child-result.json'
        stderr_path = self.output / 'trajectory-child-stderr.log'
        if result_path.exists() or stderr_path.exists():
            raise ValueError('trajectory output already exists; do not retry')
        args = [sys.executable, '-B', str(self.worker_path),
                '--database', str(self.database), '--database-sha256', self.database_sha,
                '--contract', str(self.contract_path), '--contract-sha256', self.contract_sha,
                '--source-manifest-sha256', self.manifest_sha, '--output', str(result_path)]
        with stderr_path.open('x') as err:
            child = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
            try:
                for line in child.stdout:
                    if line.startswith(PROGRESS):
                        value = json.loads(line[len(PROGRESS):])
                        if not isinstance(value, dict):
                            raise ValueError('invalid trajectory progress')
                        progress(value)
                rc = child.wait()
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
                raise
        if rc != 0:
            raise RuntimeError('trajectory subprocess failed with exit code %d; result preserved' % rc)
        if not result_path.is_file():
            raise RuntimeError('trajectory child omitted its result')
        record = json.loads(result_path.read_bytes())
        required = {'kind', 'status', 'database_sha256', 'contract_sha256',
                    'source_manifest_sha256', 'worker_sha256', 'transport_open_count',
                    'oracle_result', 'original_trajectory_invocations', 'numerical_tolerances'}
        if set(record) != required or record['kind'] != 'original_complete_trajectory_isolated_v1':
            raise ValueError('invalid trajectory child result schema')
        if (record['status'] != 'completed' or record['database_sha256'] != self.database_sha or
                record['contract_sha256'] != self.contract_sha or
                record['source_manifest_sha256'] != self.manifest_sha or
                record['worker_sha256'] != self.worker_sha or
                record['original_trajectory_invocations'] != 1 or
                record['numerical_tolerances'] != [1e-8, 1e-8] or
                type(record['transport_open_count']) is not int or record['transport_open_count'] < 1 or
                not isinstance(record['oracle_result'], dict)):
            raise ValueError('trajectory child source, binding, tolerance or execution differs')
        if sha(self.worker_path) != self.worker_sha or sha(self.contract_path) != self.contract_sha:
            raise ValueError('trajectory execution identity changed after run')
        self.child_open_count = record['transport_open_count']
        self.completed = True
        return record['oracle_result']
