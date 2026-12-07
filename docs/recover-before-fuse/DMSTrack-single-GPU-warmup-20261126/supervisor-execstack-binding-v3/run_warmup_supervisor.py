"""One admitted 216 warmup, preserving all outputs and preventing retries.

The only stoppable service is the fresh service created by this invocation,
bound by a random description token, systemd InvocationID and exact cgroup.
No CUDA or author code is imported here. This is not formal cost qualification.
"""
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback
import uuid

from warmup_host_monitor import GPU_UUID, expected_cgroup, observe, process_start_ticks

DATA = pathlib.Path('/run/media/lbin/data')
PYTHON_SHA = '86218f1fea98925ca342227fbcc314c0a71e44ef79edb9c5f5be92e18ea55c0f'
ENTRY_SHA = '06bdac42244abc976ea692068c4f449a85237c267b560e12fe1161e153afce6b'


def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def write_new(path, value):
    with pathlib.Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def data_path(value):
    path = pathlib.Path(value)
    if not path.is_absolute() or '..' in path.parts or path == DATA:
        raise ValueError('dedicated absolute data path required')
    path.relative_to(DATA)
    if path.resolve() != path:
        raise ValueError('data path contains symlink')
    return path


def exact_contract(binding):
    required = {'CPU_threads': 2, 'original_native_num_epochs': 0,
                'CPU_memory_cap_bytes': 6442450944, 'GPU_memory_cap_bytes': 6442450944,
                'GPU_free_reserve_bytes': 2147483648, 'host_RAM_reserve_bytes': 6442450944,
                'host_disk_reserve_bytes': 8589934592, 'owned_total_output_cap_bytes': 2147483648,
                'maximum_native_execution_seconds': 21600, 'entry_source_sha256': ENTRY_SHA}
    if any(type(binding.get(key)) is not type(value) or binding[key] != value
           for key, value in required.items()):
        raise ValueError('original native scientific/resource contract differs')


def verify_inventory(record):
    path = data_path(record['path'])
    if sha(path) != record['sha256']:
        raise ValueError('admitted full-file inventory changed')
    rows = json.loads(path.read_text())
    if not rows:
        raise ValueError('empty admitted inventory')
    seen = set()
    for row in rows:
        p = pathlib.Path(row['path'])
        if str(p) in seen:
            raise ValueError('duplicate admitted file')
        seen.add(str(p))
        if row.get('type', 'file') == 'symlink':
            p.parent.resolve().relative_to(DATA)
            if not p.is_symlink() or os.readlink(str(p)) != row['target']:
                raise ValueError('admitted symlink changed')
            if hashlib.sha256(os.fsencode(row['target'])).hexdigest() != row['sha256']:
                raise ValueError('admitted symlink bytes changed')
        else:
            data_path(str(p))
            before = p.stat();digest = sha(p);after = p.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                raise ValueError('input changed during complete readback')
            if after.st_size != row['bytes'] or digest != row['sha256']:
                raise ValueError('admitted input bytes changed: ' + str(p))
    return len(rows)


def bound_report(record):
    path = data_path(record['path'])
    if sha(path) != record['sha256']:
        raise ValueError('admission report SHA differs')
    return json.loads(path.read_text())


def check_admissions(spec):
    runtime = bound_report(spec['runtime_admission'])
    if (runtime['status'] != 'original_versions_CUDA_source_and_smoke_passed' or
            runtime['frozen_package_count'] != 88 or runtime['pip_check_exit_code'] != 0 or
            runtime['python_sha256'] != PYTHON_SHA or
            runtime['versions'] != {'python': '3.7.16', 'torch': '1.12.0+cu113',
                                    'torchvision': '0.13.0+cu113', 'numpy': '1.21.6', 'CUDA': '11.3'}):
        raise ValueError('full runtime/CUDA admission not passed')
    inputs = bound_report(spec['input_admission'])
    if (inputs['status'] != 'all_original_source_features_assets_and_reference_passed' or
            inputs['frames'] != 1993 or inputs['sequences'] != 9 or
            inputs['native_binding_sha256'] != spec['native_binding']['sha256'] or
            inputs['complete_inventory_sha256'] != spec['complete_inventory']['sha256'] or
            inputs['runtime_admission_sha256'] != spec['runtime_admission']['sha256']):
        raise ValueError('full input/source/runtime join not passed')
    binding = bound_report(spec['native_binding'])
    exact_contract(binding)
    if runtime.get('required_process_environment') != {'GLIBC_TUNABLES': 'glibc.rtld.execstack=2'}:
        raise ValueError('qualified process compatibility requirement missing or changed')
    for field in ('PYTHONHOME', 'LD_LIBRARY_PATH'):
        if spec['runtime_environment'][field] != runtime['environment'][field]:
            raise ValueError('qualified runtime prefix/library search differs')
    if spec['runtime_environment']['PYTHONPATH'] != native_pythonpath(binding, pathlib.Path(spec['warmup_entry']).parent):
        raise ValueError('original ordered native import paths differ')
    if sha(binding['original_CPU_python']) != PYTHON_SHA:
        raise ValueError('original interpreter changed')
    return binding


def native_pythonpath(binding, source_directory):
    author = binding['author_source']
    return ':'.join([str(source_directory), binding['runtime_site'], binding['original_CPU_site_packages'],
                     author, author + '/DMSTrack', author + '/AB3DMOT',
                     author + '/AB3DMOT/Xinshuo_PyToolbox', author + '/V2V4Real'])


def unit_identity(properties, unit, group, description, invocation=None):
    if (properties.get('Id') != unit or properties.get('ControlGroup') != group or
            properties.get('Description') != description):
        raise ValueError('new owned service identity not proved')
    identity = properties.get('InvocationID', '')
    if len(identity) != 32 or any(c not in '0123456789abcdef' for c in identity):
        raise ValueError('systemd invocation identity unavailable')
    if invocation is not None and identity != invocation:
        raise ValueError('owned service invocation changed')
    return identity


def show_unit(unit, allow_missing=False):
    p = subprocess.run(['systemctl', '--user', 'show', unit,
        '--property=Id,ControlGroup,Description,InvocationID,LoadState'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=10)
    values = dict(line.split('=', 1) for line in p.stdout.splitlines() if '=' in line)
    missing = values.get('LoadState') == 'not-found' and not values.get('InvocationID') and not values.get('ControlGroup')
    if p.returncode and not (allow_missing and missing):
        raise ValueError('cannot read systemd service identity: ' + p.stderr)
    return values


def fresh_resources():
    # Called after all potentially lengthy full SHA reads, immediately before
    # dispatch. No other task is modified, and no GPU computation is invoked.
    gpu = subprocess.check_output(['nvidia-smi', '--id=' + GPU_UUID,
        '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'],
        universal_newlines=True, timeout=10).strip().split(',')
    if len(gpu) != 2 or gpu[0].strip() != GPU_UUID or not gpu[1].strip().isdecimal():
        raise ValueError('fresh physical GPU identity or memory is unavailable')
    free = int(gpu[1].strip()) * 1024**2
    if free < 8 * 1024**3:
        raise ValueError('original 6GiB GPU cap plus 2GiB reserve unavailable')
    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name',
        '--format=csv,noheader,nounits'], universal_newlines=True, timeout=10)
    desktop = []
    for line in raw.splitlines():
        fields = [s.strip() for s in line.split(',')]
        if len(fields) != 3:
            raise ValueError('fresh GPU process list is malformed')
        if fields[0] != GPU_UUID:
            continue
        if not fields[1].isdecimal() or fields[2] != '/usr/bin/ptyxis':
            raise ValueError('GPU has a process outside the admitted desktop baseline')
        PID = int(fields[1]);proc = pathlib.Path('/proc') / str(PID)
        start = process_start_ticks((proc / 'stat').read_text(), PID)
        if os.readlink(str(proc / 'exe')) != fields[2]:
            raise ValueError('desktop executable identity changed')
        desktop.append({'PID': PID, 'start_ticks': start, 'executable': fields[2]})
    available = int(next(line.split()[1] for line in pathlib.Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    disk = shutil.disk_usage(DATA).free
    if available < 12 * 1024**3 or len(os.sched_getaffinity(0)) < 2:
        raise ValueError('initial CPU/RAM including original reserve unavailable')
    if disk < 64 * 1024**3 + 2 * 1024**3 + 256 * 1024**2:
        raise ValueError('complete output retention and data reserve unavailable')
    return {'status': 'resource_and_capacity_passed', 'checked_at_unix': time.time(),
            'GPU_UUID': GPU_UUID, 'GPU_free_bytes': free, 'host_available_RAM_bytes': available,
            'data_free_bytes': disk, 'allowed_desktop_processes': desktop,
            'shared_desktop_diagnostic_not_formal_same_resource': True}


def execution_command(spec, child_path, work, unit, description):
    # This command creates one new unit. It cannot reuse or restart a unit.
    environment = spec['runtime_environment']
    if set(environment) != {'PYTHONHOME', 'PYTHONPATH', 'LD_LIBRARY_PATH', 'GLIBC_TUNABLES'}:
        raise ValueError('explicit four-field runtime environment required')
    if environment['GLIBC_TUNABLES'] != 'glibc.rtld.execstack=2':
        raise ValueError('only the specifically admitted executable-stack setting is allowed')
    for key in ('PYTHONHOME', 'PYTHONPATH', 'LD_LIBRARY_PATH'):
        value = environment[key]
        for part in value.split(':'):
            data_path(part)
    return ['systemd-run', '--user', '--unit=' + unit, '--description=' + description,
            '--wait', '--pipe', '--property=MemoryMax=6442450944', '--property=MemorySwapMax=0',
            '--property=CPUQuota=200%', '--property=CPUQuotaPeriodSec=100ms',
            '--property=TasksMax=128', '--property=RuntimeMaxSec=21600', '--property=Restart=no',
            'bwrap', '--die-with-parent', '--new-session', '--unshare-net', '--ro-bind', '/', '/',
            '--proc', '/proc', '--dev-bind', '/dev', '/dev', '--size', '134217728', '--tmpfs', '/tmp',
            '--bind', str(work), str(work),
            '--chdir', spec['author_working_directory'], '/usr/bin/env', '-i',
            'PATH=/usr/bin:/bin', 'LANG=C.UTF-8', 'PYTHONNOUSERSITE=1', 'PYTHONDONTWRITEBYTECODE=1',
            'CUDA_VISIBLE_DEVICES=' + GPU_UUID, 'TMPDIR=/tmp', 'MPLCONFIGDIR=/tmp/matplotlib',
            'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2',
            'XDG_CACHE_HOME=/tmp/cache'] + [
            key + '=' + environment[key] for key in sorted(environment)] + [
            spec['python'], '-B', '-s', spec['warmup_entry'], str(child_path)]


def main(specification_path):
    if sys.platform != 'linux':
        raise RuntimeError('216 Linux execution required; never execute on Mac')
    spec = json.loads(pathlib.Path(specification_path).read_text())
    state = data_path(spec['new_attempt_directory']);state.mkdir()
    control = state / 'control';control.mkdir()
    work = state / 'work';work.mkdir()
    for name in ('tmp', 'matplotlib', 'cache'):
        (work / name).mkdir()
    unit = spec['new_unit']
    group_path = expected_cgroup(spec['cgroup_directory'], unit, os.getuid())
    group = '/' + str(group_path.relative_to('/sys/fs/cgroup'))
    description = 'owned-dmstrack-warmup-' + uuid.uuid4().hex
    result = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'unit': unit, 'description': description, 'automatic_retry': False,
              'teacher2027_restarted': False, 'formal_cost_accepted': False,
              'same_resource_accepted': False, 'process_exited': True, 'exit_code': 1}
    write_new(control / 'started.json', result)
    process = None;invocation = None;GPU_samples = 0;sample_count = 0
    try:
        # Full admission comes before any new scientific process is created.
        binding = check_admissions(spec)
        for row in spec['source_files']:
            if sha(data_path(row['path'])) != row['sha256']:
                raise ValueError('admitted execution source changed')
        required = {pathlib.Path(__file__).resolve(), data_path(spec['warmup_entry']),
                    pathlib.Path(__file__).with_name('warmup_host_monitor.py').resolve()}
        if not required <= {pathlib.Path(row['path']).resolve() for row in spec['source_files']}:
            raise ValueError('controller, observer and entry must be source-bound')
        names = [pathlib.Path(row['path']).name for row in spec['source_files']]
        required_names = {'run_warmup_supervisor.py', 'warmup_host_monitor.py', 'warmup_memory_entry.py',
                          'memory_observer.py', 'native_cost_timing.py', 'original-qualified-GPU-entry.py'}
        if len(names) != len(set(names)) or not required_names <= set(names):
            raise ValueError('all execution dependencies must be source-bound uniquely')
        if spec['python'] != binding['original_CPU_python']:
            raise ValueError('interpreter path differs from qualified binding')
        if spec['author_working_directory'] != str(pathlib.Path(binding['author_source']) / 'DMSTrack'):
            raise ValueError('original native working directory differs')
        data_path(spec['author_working_directory'])
        if shutil.disk_usage(DATA).free < 64 * 1024**3 + 2 * 1024**3 + 256 * 1024**2:
            raise ValueError('complete output retention and transfer reserve not admitted')
        result['preflight_full_file_count'] = verify_inventory(spec['complete_inventory'])
        if group_path.exists():
            raise ValueError('existing service cgroup cannot be reused')
        shown = show_unit(unit, allow_missing=True)
        if shown.get('InvocationID') or shown.get('ControlGroup'):
            raise ValueError('existing service cannot be reused')
        child = dict(original_native_binding=binding, frozen_source_files=spec['source_files'],
                     original_entry_path=spec['original_entry_path'], cgroup_directory=str(group_path),
                     output=str(work / 'warmup'))
        child_path = control / 'child-specification.json';write_new(child_path, child)
        command = execution_command(spec, child_path, work, unit, description)
        write_new(control / 'exact-command.json', command)
        fresh = fresh_resources()
        write_new(control / 'fresh-resource-admission.json', fresh)
        monitor = dict(cgroup_directory=str(group_path), unit=unit, native_output=str(work),
                       control_output=str(control), allowed_desktop_processes=fresh['allowed_desktop_processes'])
        age = time.time() - fresh['checked_at_unix']
        if age < 0 or age > 60:
            raise ValueError('new physical resource admission is missing or stale')
        launched = time.monotonic()
        with (control / 'native-console.log').open('x') as console, (control / 'host-resource-samples.jsonl').open('x') as samples:
            process = subprocess.Popen(command, stdout=console, stderr=subprocess.STDOUT)
            result['process_exited'] = False
            while process.poll() is None:
                if time.monotonic() - launched > 21600:
                    raise ValueError('original warmup deadline reached')
                if group_path.exists():
                    properties = show_unit(unit, allow_missing=True)
                    if properties.get('LoadState') == 'not-found' and process.poll() is not None:
                        break
                    invocation = unit_identity(properties, unit, group, description, invocation)
                    try:
                        observation = observe(monitor)
                    except FileNotFoundError:
                        if process.poll() is not None:
                            break
                        raise
                    samples.write(json.dumps(observation, allow_nan=False) + '\n');samples.flush()
                    sample_count += 1
                    GPU_samples += bool(observation['GPU']['processes']['owned'])
                    if observation['violations']:
                        raise ValueError('owned warmup resource violation: ' + repr(observation['violations']))
                elif time.monotonic() - launched > 30:
                    raise ValueError('new owned cgroup not observable')
                time.sleep(1)
            result.update(process_exited=True, exit_code=process.returncode,
                          native_process_exit_code=process.returncode,
                          native_launch_to_terminal_seconds=time.monotonic() - launched)
        if process.returncode != 0 or not sample_count or not GPU_samples:
            raise ValueError('native execution failed or physical observations missing')
        phase = json.loads((work / 'warmup/native-cost-phase-observation.json').read_text())
        if (phase['status'] != 'native_warmup_returned_independent_readback_pending' or
                phase['completed_frame_rows'] != 1993 or phase['failed_frame_rows'] != 0):
            raise ValueError('complete native warmup return evidence missing')
        result['postflight_full_file_count'] = verify_inventory(spec['complete_inventory'])
        result['status'] = 'native_warmup_exited_full_independent_output_readback_pending'
    except BaseException as error:
        result.update(status='failed_no_retry', error_type=type(error).__name__, error=str(error), exit_code=1)
        (control / 'failure.txt').write_text(traceback.format_exc())
        if process is not None and process.poll() is None:
            try:
                # No group-name-only kill: all ownership fields must still match.
                unit_identity(show_unit(unit), unit, group, description, invocation)
                subprocess.run(['systemctl', '--user', 'stop', unit], check=True, timeout=30)
                process.wait(timeout=30)
                result.update(process_exited=True, native_process_exit_code=process.returncode,
                              only_this_new_owned_service_stopped=True)
            except BaseException as cleanup:
                result.update(process_exited=False, owned_stop_unproved_error=str(cleanup))
    finally:
        result.update(finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      physical_GPU_samples=GPU_samples, resource_samples=sample_count,
                      invocation_id=invocation, all_partial_outputs_retained=True)
        write_new(control / 'terminal.json', result)
        (control / 'terminal.sha256').write_text(sha(control / 'terminal.json') + '\n')
    return 0 if result['status'].startswith('native_warmup_exited') else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
