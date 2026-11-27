"""Opt-in, instance-scoped observation of the frozen component transaction.

This module does not replay events, patch numeric source files, change limits,
commit/rollback transactions, or open the production database. A separately
authorized caller supplies its own tracker and an exclusive trace destination.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
from pathlib import Path
import re
import time
import types


SOURCE_PINS = {
    'persistent_component_tracking.py': '8365c6b35fffba9d1989cb1b840d48003d79ef310393ed53a262a4736fb2e219',
    'persistent_component_store.py': '72a5a0cbd46eabddd07be4b8187f79ec21a96aecfb0065bfc3bd1b5062ea9745',
    'exclusive_completion_tracking.py': 'ec115aab5a8bdb7f85b25ab6f4d34f726c9f1c41839a9634fdcdd2421dd75db3',
}


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_sources(root):
    root = Path(root).resolve()
    for name, expected in SOURCE_PINS.items():
        if sha_file(root / name) != expected:
            raise ValueError('frozen capacity observer source identity differs: ' + name)
    return root


def snapshot(tracker):
    """Only SELECT on the existing connection; never load a kernel or cache."""
    db = tracker.db
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    components = []
    for component, live in db.execute('SELECT component,live FROM component_catalog ORDER BY component'):
        if type(component) is not int or component < 1 or live not in (0, 1):
            raise ValueError('unexpected component identity')
        table = 'pc%d_prefixes' % component
        count = db.execute('SELECT count(*) FROM ' + table).fetchone()[0] if table in tables else None
        member_count = db.execute('SELECT count(*) FROM component_members WHERE component=?', (component,)).fetchone()[0]
        kernel = tracker.kernels.get(component)
        components.append(dict(component=component, live=bool(live), prefix_rows=count,
                               member_rows=member_count,
                               loaded_frontier=None if kernel is None else len(kernel.frontier)))
    known = all(row['prefix_rows'] is not None for row in components)
    live_known = all(row['loaded_frontier'] is not None for row in components if row['live'])
    prefixes = sum(row['prefix_rows'] or 0 for row in components)
    frontier = sum(row['loaded_frontier'] or 0 for row in components if row['live'])
    return dict(in_transaction=db.in_transaction, components=components,
                all_prefix_tables_present=known, all_live_kernels_loaded=live_known,
                total_prefix_rows=prefixes if known else None,
                known_prefix_rows=prefixes,
                total_live_frontier=frontier if live_known else None,
                prefix_limit=tracker.config.max_total_prefix_nodes,
                frontier_limit=tracker.config.max_total_frontier,
                prefix_over_limit=None if not known else prefixes > tracker.config.max_total_prefix_nodes,
                frontier_over_limit=None if not live_known else frontier > tracker.config.max_total_frontier)


class CapacityObserver:
    def __init__(self, tracker, output, source_root):
        self.tracker = tracker
        self.source_root = verify_sources(source_root)
        self.output = Path(output)
        self.event_id = None
        self.ordinal = 0
        self.errors = []
        self.saved = []
        self.stream = None
        self.source_identities = dict(SOURCE_PINS)

    def _binding(self, obj, name, file_name, qualname):
        method = getattr(obj, name)
        if not isinstance(method, types.MethodType) or name in vars(obj):
            raise ValueError('observer requires original instance method: ' + name)
        function = method.__func__
        if (Path(inspect.getsourcefile(function)).resolve() != self.source_root / file_name
                or function.__qualname__ != qualname):
            raise ValueError('observer method provenance differs: ' + name)
        return method

    def _emit(self, phase, extra=None):
        # Observation failures do not replace the frozen method's return or
        # exception. The diagnostic receipt must reject any nonempty errors.
        try:
            payload = dict(phase=phase, ordinal=self.ordinal, event_id=self.event_id,
                           at_epoch=time.time(), process_CPU_seconds=time.process_time(),
                           snapshot=snapshot(self.tracker), extra=extra)
            self.ordinal += 1
            self.stream.write(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n')
            self.stream.flush()
        except Exception as error:
            self.errors.append(dict(phase=phase, type=type(error).__name__, message=str(error)))

    def _wrap(self, obj, name, method):
        observer = self

        @functools.wraps(method.__func__)
        def wrapped(_self, *args, **kwargs):
            previous_event = observer.event_id
            if name == 'step':
                observer.event_id = kwargs.get('event_id')
            extra = None
            if name == 'activate_kernel':
                kernel = args[0] if args else kwargs.get('kernel')
                prefix = getattr(getattr(kernel, 'db', None), 'prefix', None)
                extra = dict(kernel_namespace=prefix if isinstance(prefix, str) and re.fullmatch(r'pc[1-9][0-9]*_', prefix) else None,
                             explicit_merged_fallback=kwargs.get('fallback_parents') is not None)
            observer._emit(name + ':before', extra)
            try:
                result = method(*args, **kwargs)
            except BaseException as error:
                observer._emit(name + ':exception', dict(type=type(error).__name__, message=str(error)))
                raise
            else:
                if name == 'append_partition':
                    extra = [dict(component=c.component, predecessors=list(c.predecessors),
                                  added_count=len(c.added_indices), merge_restart=c.merge_restart) for c in result]
                elif name == '_storage_counts':
                    extra = dict(original_return=list(result))
                observer._emit(name + ':after', extra)
                return result
            finally:
                if name == 'step':
                    observer.event_id = previous_event

        setattr(obj, name, types.MethodType(wrapped, obj))
        self.saved.append((obj, name, method))

    def __enter__(self):
        if self.saved or self.stream is not None:
            raise ValueError('observer instance cannot be reused')
        tracker = self.tracker
        inference_source = ('exclusive_completion_tracking.py', '_ExclusiveRegions._component_inference') if (
            tracker._component_inference.__func__.__qualname__ == '_ExclusiveRegions._component_inference') else (
                'persistent_component_tracking.py', 'PersistentComponentTracker._component_inference')
        specs = [
            (tracker, 'step', 'persistent_component_tracking.py', 'PersistentComponentTracker.step'),
            (tracker, '_component_inference', *inference_source),
            (tracker, '_storage_counts', 'persistent_component_tracking.py', 'PersistentComponentTracker._storage_counts'),
            (tracker.store, 'append_partition', 'persistent_component_store.py', 'PersistentComponentStore.append_partition'),
            (tracker.store, 'create_kernel', 'persistent_component_store.py', 'PersistentComponentStore.create_kernel'),
            (tracker.store, 'activate_kernel', 'persistent_component_store.py', 'PersistentComponentStore.activate_kernel'),
        ]
        bindings = [(obj, name, self._binding(obj, name, source, qualname)) for obj, name, source, qualname in specs]
        self.stream = self.output.open('x', encoding='utf-8')
        try:
            for obj, name, method in bindings:
                self._wrap(obj, name, method)
            self._emit('observer:installed', dict(source_identities=self.source_identities))
        except BaseException:
            self._restore()
            self.stream.close()
            raise
        return self

    def _restore(self):
        for obj, name, _method in reversed(self.saved):
            delattr(obj, name)
        self.saved.clear()

    def __exit__(self, exception_type, exception, traceback):
        self._emit('observer:exit', dict(observation_errors=list(self.errors),
                                         original_exception_type=None if exception_type is None else exception_type.__name__))
        self._restore()
        try:
            self.stream.close()
        except Exception as error:
            self.errors.append(dict(phase='observer:close', type=type(error).__name__, message=str(error)))
        return False

    @property
    def complete_observation(self):
        return not self.errors and self.stream is not None and self.stream.closed
