"""Passive Linux memory observations; no scientific execution or qualification.

Python 3.7 compatible. Caller owns exact source/runtime admission and output
parity. There is no cache clearing, allocator reset, synchronization, affinity
change, memory cap, tensor inspection or model execution in this module.
"""
import contextlib
import functools
import json
import pathlib
import resource
import sys
import threading
import time


def proc_kib(text):
    result = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[2] == 'kB':
            result[fields[0].rstrip(':')] = int(fields[1]) * 1024
    return result


def read_text(path):
    try:
        return pathlib.Path(path).read_text()
    except OSError as error:
        return {'unavailable': type(error).__name__, 'errno': error.errno}


def read_cgroup(directory):
    """Only inspect an explicitly admitted cgroup directory; never infer it.

    An externally supplied directory must already be bound to the process by
    its cgroup and mountinfo. Even a bound directory may include other tasks.
    """
    if directory is None:
        return {'scope': 'unmapped', 'exclusive_process_accounting': False}
    result = {'directory': str(directory), 'exclusive_process_accounting': False}
    for name in ('memory.current', 'memory.peak', 'memory.max',
                 'memory.stat', 'memory.events', 'memory.events.local'):
        raw = read_text(pathlib.Path(directory) / name)
        if not isinstance(raw, str):
            result[name] = raw
        elif name in ('memory.stat', 'memory.events', 'memory.events.local'):
            result[name] = {p[0]: int(p[1]) for p in
                            (line.split() for line in raw.splitlines()) if len(p) == 2}
        else:
            value = raw.strip()
            result[name] = value if value == 'max' else int(value)
    return result


class MemoryObserver:
    def __init__(self, output, torch_module=None, cgroup_directory=None, interval=1.0):
        if sys.platform != 'linux':
            raise RuntimeError('remote Linux only; do not run on Mac')
        if interval < 0.25:
            raise ValueError('sampling interval must be at least 0.25 seconds')
        self.output = output
        self.torch = torch_module
        self.cgroup = cgroup_directory
        self.interval = interval
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.error = None
        self.started = time.monotonic()
        self.ordinal = 0
        self.frame_identity = None

    def sample(self, phase, detail=None):
        with self.lock:
            row = {'sample': self.ordinal, 'phase': phase,
                   'wall_time_unix': time.time(),
                   'elapsed_seconds': time.monotonic() - self.started,
                   'frame': self.frame_identity, 'detail': detail,
                   'timing_is_diagnostic_only': True}
            for name in ('status', 'smaps_rollup'):
                raw = read_text('/proc/self/' + name)
                row['process_' + name] = proc_kib(raw) if isinstance(raw, str) else raw
            row['process_lifetime_peak_RSS_bytes'] = resource.getrusage(
                resource.RUSAGE_SELF).ru_maxrss * 1024
            row['cgroup'] = read_cgroup(self.cgroup)
            t = self.torch
            # is_initialized does not initialize CUDA. Values are allocator
            # accounting, not total physical GPU residency or CPU allocations.
            if t is not None and t.cuda.is_initialized():
                row['cuda_allocator'] = {
                    'allocated_bytes': t.cuda.memory_allocated(),
                    'reserved_bytes': t.cuda.memory_reserved(),
                    'lifetime_peak_allocated_bytes': t.cuda.max_memory_allocated(),
                    'lifetime_peak_reserved_bytes': t.cuda.max_memory_reserved(),
                    'not_total_GPU_process_residency': True}
            self.output.write(json.dumps(row, allow_nan=False) + '\n')
            self.output.flush()
            self.ordinal += 1
            return row

    def _poll(self):
        try:
            while not self.stop.wait(self.interval):
                self.sample('periodic')
        except BaseException as error:
            self.error = error
            self.stop.set()

    def __enter__(self):
        if self.thread is not None:
            raise RuntimeError('observer cannot be reused')
        self.sample('observer_start')
        self.thread = threading.Thread(target=self._poll, name='dmstrack-memory-observer')
        self.thread.start()
        return self

    def __exit__(self, kind, error, traceback):
        self.stop.set()
        self.thread.join()
        self.sample('observer_exit', {'native_exception': kind.__name__ if kind else None,
                    'sampler_error': type(self.error).__name__ if self.error else None})
        if self.error is not None and kind is None:
            raise RuntimeError('memory sampling failed') from self.error
        return False

    @contextlib.contextmanager
    def loader(self, module, attribute, label):
        """Preserve object identity, arguments, returned values and exceptions.

        Does not keep returned arrays/state dictionaries or iterate tensors.
        The enclosing runner must separately validate every bound file SHA.
        """
        original = getattr(module, attribute)

        @functools.wraps(original)
        def observed(*args, **kwargs):
            self.sample(label + '_before')
            try:
                result = original(*args, **kwargs)
            except BaseException as error:
                self.sample(label + '_exception', {'type': type(error).__name__})
                raise
            self.sample(label + '_after')
            return result

        setattr(module, attribute, observed)
        try:
            yield
        finally:
            current = getattr(module, attribute)
            if current is observed:
                setattr(module, attribute, original)
            else:
                # Never overwrite an unexpected third-party replacement.
                raise RuntimeError('loader changed by another owner')

    @contextlib.contextmanager
    def frame(self, sequence, frame):
        if self.frame_identity is not None:
            raise RuntimeError('nested frame observation')
        self.frame_identity = {'sequence': str(sequence), 'frame': int(frame)}
        try:
            self.sample('frame_before')
            yield
        except BaseException:
            self.sample('frame_exception')
            raise
        else:
            self.sample('frame_after')
        finally:
            self.frame_identity = None

    @contextlib.contextmanager
    def core(self):
        if self.frame_identity is None:
            raise RuntimeError('tracking core outside a frame')
        self.sample('tracking_core_before')
        try:
            yield
        except BaseException:
            self.sample('tracking_core_exception')
            raise
        else:
            self.sample('tracking_core_after')
