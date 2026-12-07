"""Check the Linux CPU/solver identity before opening native V2V MHT inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(path, expected_sha256):
    if sha(path) != expected_sha256:
        raise ValueError('MHT Linux runtime contract hash differs')
    contract = json.loads(Path(path).read_bytes())
    probe = contract['historical_runtime_probe']['receipt']
    if platform.system() != 'Linux' or platform.machine() != probe['machine']:
        raise ValueError('MHT runtime requires the admitted Linux architecture')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('MHT runtime requires explicit CPU-only process isolation')
    threads = contract['required_thread_environment']
    if any(os.environ.get(key) != value for key,value in threads.items()):
        raise ValueError('MHT runtime thread environment differs')

    import numpy
    import scipy
    from scipy.optimize import _lsap
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise ValueError('MHT CPU qualification initialized CUDA')
    observed = dict(
        device='cpu', numpy=numpy.__version__, scipy=scipy.__version__,
        torch=str(torch.__version__), sqlite_version=sqlite3.sqlite_version,
        assignment_binary_sha256=sha(_lsap.__file__),
        torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    if observed != contract['required_runtime'] or platform.python_version() != probe['python']:
        raise ValueError('MHT runtime/solver differs from the frozen contract')
    return dict(contract_sha256=expected_sha256, runtime=observed,
                python=platform.python_version(), platform=platform.platform(),
                thread_environment=threads, dataset_read=False, metrics_computed=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contract', type=Path)
    parser.add_argument('expected_sha256')
    args = parser.parse_args()
    print(json.dumps(verify(args.contract,args.expected_sha256), sort_keys=True), flush=True)
