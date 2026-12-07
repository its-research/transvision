"""CUDA-visible worker admission observation; no scientific replay or tensor workload."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import datetime
import json
import platform
import shutil
import subprocess
from pathlib import Path
from clearml import Task

task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                 task_name='teacher3407 two-L40S CUDA-visible admission 20261020',
                 reuse_last_task_id=False, auto_connect_frameworks=False,
                 auto_connect_arg_parser=False)

def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError as exc:
        return {'unavailable': type(exc).__name__}

def command(args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return {'exit_code': result.returncode, 'stdout': result.stdout,
                'stderr': result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'unavailable': type(exc).__name__}

report = {'checked_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'task_id': task.id, 'hostname': platform.node(),
          'python': platform.python_version(), 'cwd': str(Path.cwd()),
          'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
          'affinity': sorted(os.sched_getaffinity(0)), 'CPU_count': os.cpu_count(),
          'scientific_replay_executed': False, 'resource_caps_added': False,
          'files': {p: read(p) for p in (
              '/proc/meminfo', '/proc/pressure/memory', '/proc/self/cgroup',
              '/sys/fs/cgroup/cpu.max', '/sys/fs/cgroup/memory.max',
              '/sys/fs/cgroup/memory.swap.max', '/sys/fs/cgroup/pids.max')}}
report['disk'] = {}
for path in (Path.cwd(), Path('/tmp'), Path.home() / '.clearml'):
    if path.exists():
        usage = shutil.disk_usage(path)
        report['disk'][str(path)] = dict(zip(('total', 'used', 'free'), usage))
report['GPU'] = command(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.used,compute_cap', '--format=csv,noheader'])
report['compute_processes'] = command(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory', '--format=csv,noheader'])
report['mounts'] = command(['df', '-B1', str(Path.cwd()), '/tmp'])
# Select exactly two GPUs from this container's three assigned devices.
rows = [line.split(',') for line in report['GPU'].get('stdout', '').strip().splitlines()]
assert len(rows) == 3 and all('L40' in row[1] for row in rows), 'Expected assigned three-L40 container'
assert not report['compute_processes'].get('stdout', '').strip(), 'Assigned GPUs have existing compute processes'
selected = [row[2].strip() for row in rows[:2]]
os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(selected)
report['selected_GPU_UUIDs'] = selected
report['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES']
import torch
report['torch'] = {'version': torch.__version__, 'CUDA_runtime': torch.version.cuda,
                   'cuda_available': torch.cuda.is_available(),
                   'cuda_devices': torch.cuda.device_count(),
                   'build': torch.__config__.show()}
if not report['torch']['cuda_available'] or report['torch']['cuda_devices'] != 2:
    raise RuntimeError('CUDA-visible probe requires exactly two selected GPUs')
report['torch']['native_architectures'] = torch.cuda.get_arch_list()
report['torch']['devices'] = [dict(logical_index=i, name=torch.cuda.get_device_name(i), capability=list(torch.cuda.get_device_capability(i)), total_memory=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())]
if 'sm_89' not in report['torch']['native_architectures'] or any(d['capability'] != [8, 9] for d in report['torch']['devices']):
    raise RuntimeError('L40 native architecture qualification failed')
print(json.dumps({'phase': 'teacher3407_CUDA_visible_resource_observation',
                  'report': report}, sort_keys=True), flush=True)
task.close()
