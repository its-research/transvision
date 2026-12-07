"""Unqualified child-only heap release after the original dataset fetch returns.

No model, sampler, collate, seed, batch, worker-count or prefetch changes. Returning
unused allocator pages is a hypothesis; full original Linux fidelity and native
qualification are still required. No live loader imports this module.
"""
import ctypes
import os


def bind_glibc_trim():
    libc = ctypes.CDLL(None)
    try:
        function = libc.malloc_trim
    except AttributeError as exc:
        raise RuntimeError('required glibc malloc_trim is unavailable') from exc
    function.argtypes = [ctypes.c_size_t]
    function.restype = ctypes.c_int

    def release():
        # Keep the CDLL alive; neither data nor RNG state is passed to libc.
        _ = libc
        value = function(0)
        if type(value) is not int or value not in (0, 1):
            raise RuntimeError('unexpected malloc_trim result')
        return value

    return release


class FetchThenRelease:
    def __init__(self, original_fetch, release, callback=None):
        self.original_fetch = original_fetch
        self.release = release
        self.callback = callback
        self.calls = 0

    def __call__(self, *args, **kwargs):
        # The original fetcher frame (including its temporary sample list) has
        # returned before release. The returned object remains strongly owned.
        result = self.original_fetch(*args, **kwargs)
        returned = self.release()
        if type(returned) is not int or returned not in (0, 1):
            raise RuntimeError('unexpected heap-release result')
        self.calls += 1
        if self.callback is not None:
            self.callback(dict(fetch_calls=self.calls, trim_result=returned))
        return result


def install_child_fetch_release(dataset_kind, worker_info, original_parent_pid,
                                release=None, callback=None):
    """Call only after the unchanged original worker initializer in the child."""
    if worker_info is None:
        raise RuntimeError('worker context required; parent patch forbidden')
    if (type(worker_info.id) is not int or worker_info.id not in range(24)
            or type(worker_info.num_workers) is not int or worker_info.num_workers != 24):
        raise RuntimeError('original24-worker identity required')
    if (type(original_parent_pid) is not int or original_parent_pid <= 0
            or original_parent_pid == os.getpid() or original_parent_pid != os.getppid()):
        raise RuntimeError('original fork parent identity differs')
    if getattr(dataset_kind, '_rbf_heap_release_owner', None) is not None:
        raise RuntimeError('do not install a second fetch wrapper')
    original_factory = dataset_kind.create_fetcher
    release = bind_glibc_trim() if release is None else release

    def factory(*args, **kwargs):
        fetcher = original_factory(*args, **kwargs)
        fetcher.fetch = FetchThenRelease(fetcher.fetch, release, callback)
        return fetcher

    dataset_kind.create_fetcher = staticmethod(factory)
    dataset_kind._rbf_heap_release_owner = os.getpid()
    return dict(kind='child_original_fetch_then_glibc_trim_unqualified_v1',
                pid=os.getpid(), parent_pid=os.getppid(), worker_id=worker_info.id,
                workers=24, original_factory_forwarding_enabled=True, parent_patch=False,
                model_or_full_pipeline_qualified=False)
