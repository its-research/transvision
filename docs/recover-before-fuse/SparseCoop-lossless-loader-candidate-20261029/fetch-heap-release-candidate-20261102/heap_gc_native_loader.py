"""Unqualified heap release around the byte-qualified GC/native loader.

The original initializer runs once. Only its child process installs the fetch
wrapper; model, collate, batch,24workers,prefetch2 and sampler are unchanged.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import types

from gc_native_loader import GCForkNativeLoader, bind_gc_original_native_builder
from fetch_heap_release import bind_glibc_trim, install_child_fetch_release
from readonly_memory_attribution import process_snapshot
from compare_frozen_pipeline_boundary import rng_digest


class ReleaseReceipt:
    def __init__(self, rank, worker_id, root):
        self.rank = rank
        self.worker_id = worker_id
        self.root = root
        self.calls = 0
        self.release = bind_glibc_trim()
        self.last = None

    def trim(self):
        self.calls += 1
        before = process_snapshot(os.getpid()) if self.calls <= 2 else None
        result = self.release()
        if self.calls <= 2:
            self.last = dict(before=before, after=process_snapshot(os.getpid()))
        return result

    def record(self, event):
        assert event['fetch_calls'] == self.calls
        if self.calls > 2:
            return
        row = dict(event, kind='original_fetch_completed_then_heap_release_v1',
                   rank=self.rank, worker_id=self.worker_id, pid=os.getpid(),
                   parent_pid=os.getppid(), memory=self.last,
                   output_object_not_changed=True, memory_benefit_not_inferred=True)
        path = self.root / ('heap-fetch-rank-%d-id-%d.jsonl' % (self.rank, self.worker_id))
        with path.open('x' if self.calls == 1 else 'a') as stream:
            stream.write(json.dumps(row) + '\n')


@dataclass(frozen=True)
class OriginalInitializerThenHeapPolicy:
    original: object
    parent_window: object
    rank: int

    def __call__(self, worker_id):
        result = self.original(worker_id)
        before = rng_digest()
        import torch
        from torch.utils.data import _DatasetKind, get_worker_info
        info = get_worker_info()
        if info is None or info.id != worker_id or info.num_workers != 24:
            raise ValueError('original worker context differs')
        root = Path(os.environ['QUALIFICATION_OUTPUT']).resolve(strict=True)
        receipt = ReleaseReceipt(self.rank, worker_id, root)
        proof = install_child_fetch_release(_DatasetKind, info, self.parent_window.parent_pid,
                                            receipt.trim, receipt.record)
        after = rng_digest()
        if before != after:
            raise ValueError('heap-policy installation changed original worker RNG')
        proof.update(rank=self.rank, original_initializer_completed_once=True,
                     original_initializer_RNG=before, after_heap_installation_RNG=after,
                     heap_source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     fetch_source_SHA256=hashlib.sha256((Path(__file__).parent / 'fetch_heap_release.py').read_bytes()).hexdigest(),
                     Torch_version=torch.__version__, model_or_optimizer_modified=False)
        with (root / ('heap-install-rank-%d-id-%d.json' % (self.rank, worker_id))).open('x') as stream:
            json.dump(proof, stream)
            stream.write('\n')
        return result


class HeapReleaseGCNativeLoader(GCForkNativeLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.num_workers != 24 or self.prefetch_factor != 2 or self.persistent_workers:
            raise ValueError('original worker/prefetch/lifetime configuration required')
        self.worker_init_fn = OriginalInitializerThenHeapPolicy(
            self.worker_init_fn, self.gc_window, self.transport_rank)


def bind_heap_gc_original_native_builder(original):
    bound = bind_gc_original_native_builder(original)
    if bound.__globals__.get('DataLoader') is not GCForkNativeLoader:
        raise ValueError('qualified original GC builder binding differs')
    namespace = dict(bound.__globals__)
    namespace['DataLoader'] = HeapReleaseGCNativeLoader
    candidate = types.FunctionType(bound.__code__, namespace, bound.__name__,
                                   bound.__defaults__, bound.__closure__)
    candidate.__kwdefaults__ = bound.__kwdefaults__
    return candidate
