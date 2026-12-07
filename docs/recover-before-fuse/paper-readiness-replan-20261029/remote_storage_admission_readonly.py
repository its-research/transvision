"""Read-only byte-valued storage prerequisite. Never dispatches or qualifies models."""
import argparse
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess


def capacity(original_bytes, max_output_bytes, reserve_bytes, available_bytes):
    values = (original_bytes, max_output_bytes, reserve_bytes, available_bytes)
    if any(type(x) is not int or x < 0 for x in values):
        raise ValueError('All capacities must be explicit nonnegative integer bytes')
    # Preserve original source while holding compact and sealed outputs together.
    required = original_bytes + 2 * max_output_bytes + reserve_bytes
    return {'required_free_bytes_before_transfer': required,
            'available_bytes': available_bytes,
            'byte_capacity_passed': available_bytes >= required}


def observe(root, original_bytes, max_output_bytes, reserve_bytes):
    path = Path(root).resolve(strict=True)
    if not path.is_dir():
        raise ValueError('Scratch root must be an existing directory')
    stats = os.statvfs(path)
    result = capacity(original_bytes, max_output_bytes, reserve_bytes,
                      stats.f_bavail * stats.f_frsize)
    versions = {}
    for name in ('numpy', 'torch', 'clearml'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        gpu = subprocess.run(['nvidia-smi', '--query-gpu=uuid,memory.total,memory.used,utilization.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True,
                             text=True, timeout=15)
        gpu_record = {'exit_code': gpu.returncode, 'stdout': gpu.stdout,
                      'stderr': gpu.stderr,
                      'visible_device_view_does_not_prove_host_mapping': True}
    except (OSError, subprocess.TimeoutExpired) as error:
        gpu_record = {'unavailable': type(error).__name__}
    try:
        memory = Path('/proc/meminfo').read_text()
    except OSError:
        memory = None
    return dict(result, at=datetime.datetime.now().astimezone().isoformat(),
                scratch_root=str(path), device_id=path.stat().st_dev,
                python_executable=os.sys.executable, python_version=platform.python_version(),
                machine=platform.machine(), package_versions=versions,
                memory_metadata=memory, gpu_metadata=gpu_record,
                byte_capacity_only=True, full_environment_or_physical_GPU_admitted=False,
                source_bytes_verified=False, numerical_acceptance=False,
                signals_sent=0, resource_limits_changed=False, files_created=0,
                task_submitted=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scratch-root', required=True)
    ap.add_argument('--original-bytes', required=True, type=int)
    ap.add_argument('--max-output-bytes', required=True, type=int)
    ap.add_argument('--reserve-bytes', required=True, type=int)
    args = ap.parse_args()
    print(json.dumps(observe(args.scratch_root, args.original_bytes,
                             args.max_output_bytes, args.reserve_bytes)))
