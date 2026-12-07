"""Read-only host observations for one admitted, newly owned warmup cgroup.

No dispatch, signals, retries, permission changes or GPU computation. The caller
must bind its actual new service and keep these samples outside that service.
Shared desktop residency is listed separately, never claimed as exclusive.
"""
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import time

GPU_UUID = 'GPU-5eb349c7-a7bc-3189-d3be-6677ed620e35'
MEMORY_CAP = 6442450944


def nonnegative(value):
    if type(value) is not int or value < 0:
        raise ValueError('missing or invalid integer counter')
    return value


def key_values(text):
    result = {}
    for line in text.splitlines():
        cells = line.split()
        if len(cells) != 2 or cells[0] in result or not cells[1].isdecimal():
            raise ValueError('invalid or duplicate cgroup counter')
        result[cells[0]] = int(cells[1])
    return result


def process_start_ticks(text, PID):
    if not text.startswith(str(PID) + ' (') or ') ' not in text:
        raise ValueError('PID stat identity differs')
    tail = text.rsplit(') ', 1)[1].split()
    return int(tail[19])


def expected_cgroup(path, unit, uid):
    if not re.fullmatch(r'rbf-dmstrack-warmup-[a-z0-9-]+\.service', unit):
        raise ValueError('not a newly named DMSTrack warmup service')
    wanted = pathlib.Path('/sys/fs/cgroup/user.slice/user-%d.slice/user@%d.service/app.slice' % (uid, uid)) / unit
    if pathlib.Path(path) != wanted or '..' in pathlib.Path(path).parts:
        raise ValueError('owned cgroup mapping differs')
    return wanted


def GPU_processes(text, GPU_UUID, owned, desktop):
    """owned/desktop map host PID to freshly checked process start ticks."""
    result = {'owned': [], 'desktop': [], 'unexpected': []}
    seen = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        cells = [cell.strip() for cell in line.split(',')]
        if len(cells) != 3:
            raise ValueError('invalid GPU process row')
        if cells[0] != GPU_UUID:
            continue
        if not cells[1].isdecimal() or not cells[2].isdecimal():
            raise ValueError('GPU process residency unavailable')
        PID, amount = int(cells[1]), int(cells[2]) * 1024**2
        if PID <= 0 or PID in seen:
            raise ValueError('duplicate or invalid GPU PID')
        seen.add(PID)
        group = 'owned' if PID in owned else 'desktop' if PID in desktop else 'unexpected'
        result[group].append({'PID': PID, 'resident_bytes': amount})
    return result


def violations(snapshot):
    result = []
    c = snapshot['cgroup']
    if nonnegative(c['memory.max']) != MEMORY_CAP or nonnegative(c['memory.swap.max']) != 0:
        result.append('original_memory_or_swap_contract_differs')
    if c['cpu.max'] != [200000, 100000] or c['pids.max'] != 128:
        result.append('original_CPU_or_process_contract_differs')
    if nonnegative(c['memory.current']) > nonnegative(c['memory.peak']):
        raise ValueError('memory current exceeds observed peak')
    if c['memory.peak'] > MEMORY_CAP:
        result.append('owned_cgroup_peak_exceeded')
    if any(nonnegative(c['memory.events'][k]) for k in ('max', 'oom', 'oom_kill')):
        result.append('owned_cgroup_limit_or_OOM_event')
    for row in snapshot['owned_processes']:
        rss = nonnegative(row['RSS_bytes']);peak = nonnegative(row['RSS_high_water_bytes'])
        if peak < rss:
            raise ValueError('RSS current exceeds observed high water')
        if peak > MEMORY_CAP:
            result.append('owned_process_RSS_peak_exceeded')
    GPU = snapshot['GPU']
    if GPU['UUID'] != GPU_UUID:
        raise ValueError('physical GPU identity differs')
    if nonnegative(GPU['free_bytes']) < 2 * 1024**3:
        result.append('original_GPU_free_reserve_violated')
    if GPU['processes']['unexpected']:
        result.append('unexpected_GPU_process')
    if len(GPU['processes']['owned']) > 1:
        result.append('more_than_one_native_GPU_process')
    if any(nonnegative(row['resident_bytes']) > MEMORY_CAP for row in GPU['processes']['owned']):
        result.append('owned_physical_GPU_residency_exceeded')
    if nonnegative(snapshot['host_available_RAM_bytes']) < MEMORY_CAP:
        result.append('original_host_RAM_reserve_violated')
    if nonnegative(snapshot['data_free_bytes']) < 8 * 1024**3:
        result.append('original_host_disk_reserve_violated')
    if nonnegative(snapshot['native_output_bytes']) > 2 * 1024**3:
        result.append('original_native_output_budget_exceeded')
    if nonnegative(snapshot['control_output_bytes']) > 256 * 1024**2:
        result.append('control_log_budget_exceeded')
    return result


def directory_bytes(path):
    total = 0
    root = pathlib.Path(path)
    if root.is_symlink():
        raise ValueError('output root symlink forbidden')
    if not root.exists():
        return 0
    for p in root.rglob('*'):
        if p.is_symlink():
            raise ValueError('output member symlink forbidden')
        if p.is_file():
            total += p.stat().st_size
    return total


def command(arguments):
    return subprocess.check_output(arguments, universal_newlines=True, timeout=10)


def observe(spec):
    if sys.platform != 'linux':
        raise RuntimeError('host observations must run on 216 Linux')
    cgroup = expected_cgroup(spec['cgroup_directory'], spec['unit'], os.getuid())
    if cgroup.is_symlink() or cgroup.resolve() != cgroup:
        raise ValueError('cgroup symlink or unexpected root mapping')
    values = {}
    for name in ('memory.max', 'memory.swap.max', 'memory.current', 'memory.peak', 'pids.max'):
        raw = (cgroup / name).read_text().strip()
        if not raw.isdecimal():
            raise ValueError('required bounded resource counter missing: ' + name)
        values[name] = int(raw)
    quota = (cgroup / 'cpu.max').read_text().split()
    if len(quota) != 2 or not all(x.isdecimal() for x in quota):
        raise ValueError('bounded CPU quota missing')
    values['cpu.max'] = list(map(int, quota))
    values['memory.events'] = key_values((cgroup / 'memory.events').read_text())
    values['memory.stat'] = key_values((cgroup / 'memory.stat').read_text())
    # membership plus start ticks are sampled, never inferred from process name.
    relative = '/' + str(cgroup.relative_to('/sys/fs/cgroup'))
    PID_set = set()
    for path in [cgroup / 'cgroup.procs'] + list(cgroup.rglob('cgroup.procs')):
        PID_set.update(int(x) for x in path.read_text().split())
    owned = {};rows = [];disappeared = []
    for PID in sorted(PID_set):
        proc = pathlib.Path('/proc') / str(PID)
        try:
            start = process_start_ticks((proc / 'stat').read_text(), PID)
            group = (proc / 'cgroup').read_text().strip()
            if not (group == '0::' + relative or group.startswith('0::' + relative + '/')):
                raise ValueError('process left owned cgroup')
            status = {}
            for line in (proc / 'status').read_text().splitlines():
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    fields = line.split()
                    if len(fields) != 3 or fields[2] != 'kB':
                        raise ValueError('process RSS unit unavailable')
                    status[fields[0][:-1]] = int(fields[1]) * 1024
            if process_start_ticks((proc / 'stat').read_text(), PID) != start:
                raise ValueError('owned PID reused during sample')
            if set(status) != {'VmRSS', 'VmHWM'}:
                raise ValueError('process RSS sample unavailable')
            owned[PID] = start
            rows.append({'PID': PID, 'start_ticks': start, 'RSS_bytes': status['VmRSS'],
                         'RSS_high_water_bytes': status['VmHWM']})
        except FileNotFoundError:
            disappeared.append(PID)
    desktop = {}
    for original in spec['allowed_desktop_processes']:
        PID = original['PID'];proc = pathlib.Path('/proc') / str(PID)
        if original['executable'] != '/usr/bin/ptyxis':
            raise ValueError('only explicitly recorded desktop terminal may coexist')
        try:
            if (process_start_ticks((proc / 'stat').read_text(), PID) != original['start_ticks'] or
                    os.readlink(str(proc / 'exe')) != original['executable']):
                raise ValueError('desktop baseline PID identity changed')
            desktop[PID] = original['start_ticks']
        except FileNotFoundError:
            pass
    GPU_rows = [line.split(',') for line in command(['nvidia-smi', '--id=' + GPU_UUID,
        '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits']).splitlines() if line.strip()]
    if len(GPU_rows) != 1 or len(GPU_rows[0]) != 2 or GPU_rows[0][0].strip() != GPU_UUID:
        raise ValueError('physical GPU observation unavailable')
    free = GPU_rows[0][1].strip()
    if not free.isdecimal():
        raise ValueError('physical GPU free-memory counter unavailable')
    GPU = GPU_processes(command(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                                 '--format=csv,noheader,nounits']), GPU_UUID, owned, desktop)
    mem = next(line.split() for line in pathlib.Path('/proc/meminfo').read_text().splitlines()
               if line.startswith('MemAvailable:'))
    if mem[2] != 'kB':
        raise ValueError('host RAM unit unavailable')
    data = pathlib.Path('/run/media/lbin/data')
    fs = os.statvfs(str(data))
    result = {'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'monotonic_seconds': time.monotonic(), 'cgroup': values,
              'owned_cgroup': str(cgroup), 'owned_processes': rows,
              'processes_disappeared_during_sample': disappeared,
              'GPU': {'UUID': GPU_UUID, 'free_bytes': int(free) * 1024**2, 'processes': GPU},
              'host_available_RAM_bytes': int(mem[1]) * 1024,
              'data_free_bytes': fs.f_bavail * fs.f_frsize,
              'native_output_bytes': directory_bytes(spec['native_output']),
              'control_output_bytes': directory_bytes(spec['control_output']),
              'GPU_peaks_are_sampled_not_exact': True,
              'memory_stat_is_current_not_peak_decomposition': True,
              'formal_cost_accepted': False, 'same_resource_accepted': False}
    result['violations'] = violations(result)
    return result


if __name__ == '__main__':
    # One observation only. A launcher must separately own its terminal and
    # enforce the original deadline; this module cannot stop anything.
    print(json.dumps(observe(json.loads(pathlib.Path(sys.argv[1]).read_text())), indent=2))
