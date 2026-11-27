"""Unexecuted Linux diagnostic helper; does not import or launch an oracle.

Profile each process separately. Cumulative function times overlap; only own
times may be added. Instrumented wall time is never a performance benchmark.
The caller must pin this source, use a fresh output directory, and prove full
arm/worker coverage independently. A final profile is not numerical acceptance.
"""
import cProfile
import json
import math
import os
from pathlib import Path
import pstats
import sys
import threading
import time


class ProcessProfile:
    def __init__(self, directory, role, checkpoint_calls=128):
        if sys.platform != 'linux' or not __debug__:
            raise RuntimeError('assertions-enabled Linux required')
        if role not in ('parent', 'worker'):
            raise ValueError('explicit process role required')
        if type(checkpoint_calls) is not int or checkpoint_calls < 1:
            raise ValueError('positive checkpoint interval required')
        directory = Path(directory).absolute()
        if (not directory.is_dir() or
                any(p.is_symlink() for p in (directory, *directory.parents))):
            raise ValueError('ordinary existing output directory required')
        self.pid, self.thread = os.getpid(), threading.get_ident()
        # Exclusive process directory prevents overwriting any prior attempt.
        self.output = directory / ('%s-%s' % (role, self.pid))
        self.output.mkdir()
        self.role = role
        self.interval = checkpoint_calls
        self.profile = cProfile.Profile()
        self.calls = self.failures = self.writes = 0
        self.observed_wall = self.observed_thread_cpu = 0.0
        self.active = self.closed = False

    def _identity(self):
        if (os.getpid(), threading.get_ident()) != (self.pid, self.thread):
            raise RuntimeError('profile cannot cross process or thread')

    def invoke(self, function, *args, **kwargs):
        self._identity()
        if self.active or self.closed:
            raise RuntimeError('no nested or closed profile invocation')
        if sys.getprofile() is not None:
            raise RuntimeError('existing profiler must not be replaced')
        self.active = True
        start, cpu = time.perf_counter(), time.thread_time()
        failure = False
        self.profile.enable()
        try:
            return function(*args, **kwargs)
        except BaseException:
            failure = True
            self.failures += 1
            raise
        finally:
            self.profile.disable()
            self.observed_wall += time.perf_counter() - start
            self.observed_thread_cpu += time.thread_time() - cpu
            self.calls += 1
            self.active = False
            # Failure propagates unchanged; a checkpoint failure must not hide it.
            if not failure and self.calls % self.interval == 0:
                self.checkpoint(final=False)

    def checkpoint(self, *, final, cache_stats=None):
        self._identity()
        if type(final) is not bool or self.active or self.closed:
            raise RuntimeError('idle open profile and explicit terminal flag required')
        stats = pstats.Stats(self.profile).stats if self.calls else {}
        rows = []
        for (file, line, function), (primitive, total, own, cumulative, callers) in stats.items():
            rows.append(dict(file=file, line=line, function=function,
                             primitive_calls=primitive, total_calls=total,
                             own_seconds=own, cumulative_seconds=cumulative,
                             callers=[dict(file=k[0], line=k[1], function=k[2],
                                           stats=list(v) if isinstance(v, tuple) else v)
                                      for k, v in sorted(callers.items())]))
        rows.sort(key=lambda row: (-row['own_seconds'], row['file'], row['line']))
        if cache_stats is not None:
            if not isinstance(cache_stats, dict):
                raise TypeError('cache counters must be a dictionary')
            for key, value in cache_stats.items():
                if (type(key) is not str or type(value) not in (int, float) or
                        not math.isfinite(value) or value < 0):
                    raise ValueError('finite nonnegative cache counters required')
        report = dict(role=self.role, pid=self.pid, thread=self.thread,
                      completed_invocations=self.calls, failed_invocations=self.failures,
                      observed_wall_seconds=self.observed_wall,
                      observed_thread_CPU_seconds=self.observed_thread_cpu,
                      final=final, function_rows=rows, cache_counters=cache_stats,
                      cumulative_function_times_overlap=True,
                      timing_includes_profiler_overhead=True,
                      checkpoint_IO_excluded_from_observed_wall=True,
                      all_worker_coverage_proven=False,
                      numerical_acceptance=False, formal_performance_result=False)
        path = self.output / ('checkpoint-%06d.json' % self.writes)
        with path.open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        self.writes += 1
        if final:
            self.closed = True
        return path
