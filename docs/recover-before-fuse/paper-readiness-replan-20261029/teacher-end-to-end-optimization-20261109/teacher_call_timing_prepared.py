"""Prepared Linux-only scoped timing; no oracle import or dispatch.

Use separately within each parent/worker. Nested inclusive times overlap and
must not be summed. Formal runtime comparisons must disable this observer.
"""
from contextlib import contextmanager
from functools import wraps
import os
import sys
import threading
import time


class CallTiming:
    def __init__(self):
        if sys.platform != 'linux':
            raise RuntimeError('Only measure on Linux')
        self.pid = os.getpid()
        self.thread = threading.get_ident()
        self.stack = []
        self.rows = {}

    def wrap(self, name, function):
        if name in self.rows:
            raise ValueError('Duplicate measurement name')
        row = self.rows[name] = dict(calls=0, failures=0, inclusive_wall=0.,
                                    exclusive_wall=0., inclusive_thread_CPU=0.,
                                    exclusive_thread_CPU=0.)

        @wraps(function)
        def observed(*args, **kwargs):
            if os.getpid() != self.pid or threading.get_ident() != self.thread:
                raise RuntimeError('Observer must be local to its worker and thread')
            frame = [time.perf_counter(), time.thread_time(), 0., 0.]
            self.stack.append(frame)
            row['calls'] += 1
            try:
                return function(*args, **kwargs)
            except BaseException:
                row['failures'] += 1
                raise
            finally:
                wall = time.perf_counter() - frame[0]
                cpu = time.thread_time() - frame[1]
                if self.stack.pop() is not frame:
                    raise RuntimeError('Invalid observation nesting')
                row['inclusive_wall'] += wall
                row['inclusive_thread_CPU'] += cpu
                row['exclusive_wall'] += wall - frame[2]
                row['exclusive_thread_CPU'] += cpu - frame[3]
                if self.stack:
                    self.stack[-1][2] += wall
                    self.stack[-1][3] += cpu
        return observed

    @contextmanager
    def installed(self, bindings):
        """bindings: (unique label, module or class, existing attribute name)."""
        saved = []
        try:
            for label, owner, name in bindings:
                original = getattr(owner, name)
                if not callable(original):
                    raise TypeError('Callable measurement target required')
                replacement = self.wrap(label, original)
                setattr(owner, name, replacement)
                saved.append((owner, name, original, replacement))
            yield self
        finally:
            changed = False
            for owner, name, original, replacement in reversed(saved):
                changed |= getattr(owner, name) is not replacement
                setattr(owner, name, original)
            if changed:
                raise RuntimeError('Measured binding changed during observation')

    def report(self):
        if self.stack:
            raise RuntimeError('Unfinished observed calls')
        return dict(pid=self.pid, thread=self.thread, functions=self.rows,
                    inclusive_times_overlap=True, observer_overhead_included=True,
                    formal_performance_result=False, numerical_equivalence_proven=False)
