"""Fresh local resource/identity gate for the once-authorized historical CUDA case."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
from uuid import UUID


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def admit(entry):
    assert platform.system() == 'Linux' and platform.machine() == 'x86_64'
    runtime = Path('/home/lbin/rbf-branch-state-runtime-20261021')
    staging = Path('/home/lbin/rbf-branch-state-authorized-20261021')
    assert Path(sys.prefix).resolve() == (runtime/'venv').resolve()
    assert sys.version_info[:2] == (3,12)
    lock = (runtime/'branch-state-dispatch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    admission = json.loads((staging/'resource-admission.json').read_bytes())
    assert admission['single_GPU_scope'] == 'historical0000/195events/56389states'
    assert admission['workload_resource_admitted'] is True
    assert admission['required_GPU_UUID'] == 'GPU-68c03b8c-acc3-421c-0e7a-8da0bb9ad3fa'
    assert admission['entry_sha256'] == sha(entry)
    assert admission['hostname'] == socket.gethostname()
    checked = datetime.datetime.fromisoformat(admission['checked_at'])
    assert 0 <= (datetime.datetime.now(datetime.timezone.utc)-checked).total_seconds() < 300
    for field in ('required_disk_free_bytes','required_RAM_available_bytes'):
        assert type(admission[field]) is int and admission[field] > 0
    assert shutil.disk_usage(staging).free > admission['required_disk_free_bytes']
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))) * 1024
    assert available > admission['required_RAM_available_bytes']
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    assert not any(line.split(',')[0].strip() == admission['required_GPU_UUID'] for line in apps.splitlines())
    os.environ.update(CUDA_VISIBLE_DEVICES=admission['required_GPU_UUID'], NVIDIA_TF32_OVERRIDE='0',
        TORCH_ALLOW_TF32_CUBLAS_OVERRIDE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    import torch
    import numpy
    import scipy
    assert str(torch.__version__) == '2.6.0+cu124' and torch.version.cuda == '12.4'
    assert numpy.__version__ == '1.26.4' and scipy.__version__ == '1.14.1'
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (8,6)
    assert 'sm_86' in torch.cuda.get_arch_list()
    native = torch.cuda.get_device_properties(0).uuid
    physical = UUID(str(native).removeprefix('GPU-'))
    assert physical.bytes == bytes(native.bytes)
    assert 'GPU-'+str(physical) == admission['required_GPU_UUID']
    return staging, lock
