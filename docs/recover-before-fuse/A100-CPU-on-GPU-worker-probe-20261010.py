"""Bounded ClearML environment observation; no replay or source payload."""
import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import platform
import subprocess
from pathlib import Path
from clearml import Task

task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                 task_name='A100 CPU environment probe through existing GPU worker',
                 reuse_last_task_id=False, auto_connect_frameworks=False,
                 auto_connect_arg_parser=False)
print(json.dumps({'phase': 'resource_probe_start', 'task_id': task.id,
                  'python': platform.python_version()}), flush=True)
paths = ('/proc/self/cgroup', '/sys/fs/cgroup/memory.max',
         '/sys/fs/cgroup/memory.swap.max', '/sys/fs/cgroup/cpu.max',
         '/sys/fs/cgroup/memory/memory.limit_in_bytes',
         '/sys/fs/cgroup/memory/memory.memsw.limit_in_bytes',
         '/sys/fs/cgroup/cpu/cpu.cfs_quota_us',
         '/sys/fs/cgroup/cpu/cpu.cfs_period_us')
report = {'task_id': task.id, 'files': {}, 'scientific_replay_executed': False, 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES']}
try:
    import torch
except ImportError:
    report['torch'] = {'available': False, 'runtime_qualified': False}
else:
    report['torch'] = {'version': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'cuda_devices': torch.cuda.device_count()}
    if report['torch']['cuda_available'] or report['torch']['cuda_devices']:
        raise RuntimeError('CPU-only task exposes CUDA')
for name in paths:
    try:
        report['files'][name] = Path(name).read_text().strip()
    except OSError as exc:
        report['files'][name] = {'unavailable': type(exc).__name__}
for key, command in (
        ('GPU', ['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.used', '--format=csv,noheader']),
        ('disk', ['df', '-B1', '/'])):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    report[key] = {'exit_code': result.returncode, 'stdout': result.stdout,
                   'stderr': result.stderr}
print(json.dumps({'phase': 'resource_probe_result', 'report': report}), flush=True)
task.close()
