"""Observe original runtime resources; no CPU/RAM/GPU caps are added."""
def observe_storage_runtime(task, base, plan, stage):
    import shutil
    import subprocess
    import datetime
    disks = shutil.disk_usage(base)
    model = plan['storage_capacity_admission']
    assert model['historical_four_sequence_plus_archive_bytes'] == 227250883255
    assert model['available_headroom_multiplier'] == 2
    required = model['historical_four_sequence_plus_archive_bytes'] * model['available_headroom_multiplier']
    assert required == model['required_free_bytes_after_input_preparation']
    affinity = sorted(os.sched_getaffinity(0))
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
            memory[key + '_bytes'] = int(value.split()[0]) * 1024
    observation = {
        'stage': stage, 'task_id': task.id,
        'observed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'selected_GPU_UUIDs': plan['admitted_GPU_UUIDs'],
        'CPU_affinity': affinity, 'memory': memory,
        'memory_pressure': Path('/proc/pressure/memory').read_text(),
        'disk_free_bytes': disks.free, 'disk_total_bytes': disks.total,
        'capacity_basis': model,
        'capacity_is_empirical_not_a_seed3407_upper_bound': True,
        'new_resource_caps_added': False, 'scientific_acceptance': False,
    }
    for name in ('cpu.max', 'memory.max', 'memory.swap.max', 'pids.max'):
        p = Path('/sys/fs/cgroup') / name
        observation[name] = p.read_text().strip() if p.exists() else None
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu',
         '--format=csv,noheader'], capture_output=True, text=True, timeout=20, check=True)
    observation['GPU_observation'] = result.stdout
    observation['admission_passed'] = len(affinity) >= 4 and disks.free >= required
    path = base / ('resource-' + stage + '.json')
    write(path, observation)
    task.upload_artifact('resource-' + stage, artifact_object=path, wait_on_upload=True)
    print(json.dumps({'phase': 'teacher_storage_runtime_admission', **observation}), flush=True)
    assert observation['admission_passed'], 'current runtime does not meet declared four-rank disk/CPU admission'
    return observation
