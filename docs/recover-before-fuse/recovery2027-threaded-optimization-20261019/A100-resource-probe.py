"""Bounded, read-only task-local observation; no CUDA initialization or replay."""
import datetime
import json
import os
import pathlib
import platform
import subprocess

def main():
    print(json.dumps({'phase':'resource_probe_start','at':datetime.datetime.now(datetime.timezone.utc).isoformat()}),flush=True)
    report={'observed_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'python':platform.python_version(),'CPU_affinity':sorted(os.sched_getaffinity(0)),
            'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'NVIDIA_VISIBLE_DEVICES':os.environ.get('NVIDIA_VISIBLE_DEVICES'),
            'files':{},'commands':{},'scientific_acceptance':False,
            'CPU_ownership_verified':False,'restart_admitted':False}
    for name in ('/proc/self/cgroup','/proc/meminfo','/proc/pressure/memory',
                 '/sys/fs/cgroup/cpu.max','/sys/fs/cgroup/cpuset.cpus.effective',
                 '/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory.swap.max',
                 '/sys/fs/cgroup/cpu/cpu.cfs_quota_us','/sys/fs/cgroup/cpu/cpu.cfs_period_us'):
        try:report['files'][name]=pathlib.Path(name).read_text()[:32768]
        except OSError as exc:report['files'][name]={'unavailable':type(exc).__name__}
    for key,command in (
        ('GPU',['nvidia-smi','--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits']),
        ('compute_processes',['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits']),
        ('disk',['df','-B1','/'])):
        try:
            result=subprocess.run(command,capture_output=True,text=True,timeout=15)
            report['commands'][key]={'exit_code':result.returncode,'stdout':result.stdout[:65536],'stderr':result.stderr[:4096]}
        except (OSError,subprocess.TimeoutExpired) as exc:
            report['commands'][key]={'unavailable':type(exc).__name__}
    print(json.dumps({'phase':'resource_probe_result','report':report},sort_keys=True),flush=True)

if __name__=='__main__':main()
