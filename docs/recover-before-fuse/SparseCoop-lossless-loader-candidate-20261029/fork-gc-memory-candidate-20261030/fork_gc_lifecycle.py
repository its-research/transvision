"""Undeployed fork heap lifecycle candidate; no data/model/budget substitutions.

Only cyclic-GC lifetime changes: freeze the existing parent heap during fork,
restore parent enabled/frozen status afterward, enable GC for new child objects.
Generation ages/counts are intentionally not claimed identical. This cannot
prevent reference-count COW or guarantee peak memory or full training stability.
"""
from dataclasses import dataclass
import gc
import multiprocessing
import os


def gc_metadata():
    return dict(enabled=gc.isenabled(), frozen_objects=gc.get_freeze_count(),
                thresholds=list(gc.get_threshold()), counts=list(gc.get_count()))


class ParentFreezeWindow:
    def __init__(self):
        self.parent_pid = os.getpid()
        self.active = False
        self.used = False
        self.before = None
        self.frozen_count = None
        self.after = None

    def __enter__(self):
        if self.active or self.used or os.getpid() != self.parent_pid:
            raise ValueError('single parent fork window required')
        if multiprocessing.get_context().get_start_method() != 'fork':
            raise ValueError('candidate admits POSIX fork only')
        self.before = gc_metadata()
        if self.before['frozen_objects'] != 0:
            raise ValueError('preserve preexisting permanent GC generation')
        self.used = True
        try:
            gc.disable()
            gc.freeze()
            self.frozen_count = gc.get_freeze_count()
            if self.frozen_count <= 0:
                raise ValueError('frozen parent heap evidence missing')
            self.active = True
            return self
        except BaseException:
            gc.unfreeze()
            if self.before['enabled']:
                gc.enable()
            else:
                gc.disable()
            raise

    def __exit__(self, kind, value, trace):
        if os.getpid() != self.parent_pid or not self.active:
            raise ValueError('only the original active parent restores GC')
        try:
            gc.unfreeze()
        finally:
            if self.before['enabled']:
                gc.enable()
            else:
                gc.disable()
            self.active = False
        self.after = gc_metadata()
        if (self.after['enabled'] != self.before['enabled']
                or self.after['frozen_objects'] != 0
                or self.after['thresholds'] != self.before['thresholds']):
            raise ValueError('original parent GC flags/thresholds not restored')
        return False


@dataclass(frozen=True)
class OriginalWorkerInitializerAfterFreeze:
    original_initializer: object
    window: ParentFreezeWindow

    def __call__(self, worker_id):
        if (os.getpid() == self.window.parent_pid or not self.window.active
                or not callable(self.original_initializer)
                or type(worker_id) is not int or worker_id < 0):
            raise ValueError('actual inherited child and original initializer required')
        if gc.get_freeze_count() <= 0:
            raise ValueError('inherited frozen heap missing')
        gc.enable()
        # Original function, partial arguments, worker ID and seed order retained.
        return self.original_initializer(worker_id)
