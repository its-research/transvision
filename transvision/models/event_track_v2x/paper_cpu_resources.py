"""Fixed single-thread CPU settings for isolated paper resource trials."""
import os
import platform
import sqlite3

from .detection_cache_v2 import sha_file

CPU_ENV = dict.fromkeys((
    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE',
), '1')
CPU_ENV.update(CUDA_VISIBLE_DEVICES='', PYTHONHASHSEED='0')


def configure():
    if any(os.environ.get(name) != value for name, value in CPU_ENV.items()):
        raise ValueError('CPU resource thread environment differs from the measurement settings')
    import numpy
    import scipy
    from scipy.optimize import _lsap
    import torch

    if torch.cuda.is_initialized():
        raise ValueError('CPU resource trial initialized CUDA')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return dict(device='cpu', machine=platform.machine(), python=platform.python_version(),
                numpy=numpy.__version__, scipy=scipy.__version__, torch=str(torch.__version__),
                sqlite_version=sqlite3.sqlite_version, assignment_binary_sha256=sha_file(_lsap.__file__),
                torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None)
