"""Undeployed GC lifetime adapter around byte-qualified original loader.

No change to original model, dataset, sampler, collate, worker seed function,
batch,24workers,prefetch2 or tensor transport. Actual Linux fork fidelity and
memory effects remain unverified until a separate authorized control.
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import types

from fork_gc_lifecycle import ParentFreezeWindow, OriginalWorkerInitializerAfterFreeze, gc_metadata
from qualified_native_loader import NativeAttestedLoader, bind_original_native_builder, read_own_memory
from compare_frozen_pipeline_boundary import rng_digest


@dataclass(frozen=True)
class SeedAndPolicyReceipt:
    original_initializer: object
    rank: int

    def __call__(self, worker_id):
        result = self.original_initializer(worker_id)
        before = rng_digest()
        if type(worker_id) is not int or worker_id not in range(24):
            raise ValueError('original worker ID0..23 required')
        root = Path(os.environ['QUALIFICATION_OUTPUT']).resolve(strict=True)
        source = Path(self.original_initializer.func.__code__.co_filename)
        keywords = self.original_initializer.keywords
        if (keywords.get('num_workers') != 24 or keywords.get('rank') != self.rank
                or keywords.get('seed') != 1337):
            raise ValueError('original worker initializer binding differs')
        record = dict(kind='original_initializer_after_inherited_GC_freeze_v1',
            rank=self.rank,worker_id=worker_id,pid=os.getpid(),parent_pid=os.getppid(),
            original_initializer_keywords=dict(keywords),
            original_initializer_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            GC=gc_metadata(),own_memory=read_own_memory())
        if not record['GC']['enabled'] or record['GC']['frozen_objects'] <= 0:
            raise ValueError('new child objects require GC with inherited heap frozen')
        if before != rng_digest():
            raise ValueError('policy evidence changed original worker RNG')
        record['after_original_initializer_rng_sha256'] = before
        with (root/('gc-worker-rank-%d-id-%d.json'%(self.rank,worker_id))).open('x') as stream:
            json.dump(record,stream);stream.write('\n')
        return result


class GCForkNativeLoader(NativeAttestedLoader):
    def __init__(self,*args,**kwargs):
        # Original NativeAttestedLoader validates original initializer first.
        super().__init__(*args,**kwargs)
        original = self.worker_init_fn
        self.gc_window = ParentFreezeWindow()
        self.worker_init_fn = OriginalWorkerInitializerAfterFreeze(
            SeedAndPolicyReceipt(original,self.transport_rank),self.gc_window)

    def __iter__(self):
        with self.gc_window:
            original_iterator = super().__iter__()
        # Standard iterator/sample generation and its legitimate RNG draws remain.
        root = Path(os.environ['QUALIFICATION_OUTPUT']).resolve(strict=True)
        proof = dict(kind='parent_fork_GC_window_closed_v1',rank=self.transport_rank,
            parent_pid=self.gc_window.parent_pid,before=self.gc_window.before,
            frozen_count_during_fork=self.gc_window.frozen_count,after=self.gc_window.after,
            parent_enabled_and_unfrozen_status_restored=True,
            generation_ages_or_counts_unchanged_not_claimed=True,
            original_workers=self.num_workers,original_prefetch=self.prefetch_factor,
            original_batch_size=self.batch_sampler.batch_size)
        with (root/('gc-parent-rank-%d.json'%self.transport_rank)).open('x') as stream:
            json.dump(proof,stream);stream.write('\n')
        return original_iterator


def bind_gc_original_native_builder(original):
    # Retain original author SHA and original native loader/source admission.
    bound = bind_original_native_builder(original)
    if bound.__globals__.get('DataLoader') is not NativeAttestedLoader:
        raise ValueError('qualified original loader binding changed')
    namespace = dict(bound.__globals__)
    namespace['DataLoader'] = GCForkNativeLoader
    candidate = types.FunctionType(bound.__code__,namespace,bound.__name__,
                                   bound.__defaults__,bound.__closure__)
    candidate.__kwdefaults__ = bound.__kwdefaults__
    return candidate
