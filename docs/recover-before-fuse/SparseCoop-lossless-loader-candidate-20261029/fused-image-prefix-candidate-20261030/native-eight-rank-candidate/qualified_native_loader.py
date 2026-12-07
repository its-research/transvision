"""Undeployed native-loader integration. No model, sampler or RNG substitution.

The original worker collate is executed once. A small envelope carries its full
batch digest across the existing worker pipe. The parent rejects any difference
before handing the decoded batch to the unchanged native training step.
"""
from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import types

from torch.utils.data import DataLoader, get_worker_info
from compare_frozen_pipeline_boundary import digest, rng_digest
from lossless_image_loader import AUTHOR_BUILDER_SHA, _replace_image, encode_image, decode_image

CODEC_SHA = '00cfb4ab78ac3a63dad186bcdbca15d8760b2bcb5258ef76d9c735389b45b4c4'
BOUNDARY_SHA = 'dcbdce55ee5e1929eec304566b1e752ae0c1f4b2a25089438a275b8e0c3ab40d'


@dataclass(frozen=True)
class BatchEnvelope:
    packed_batch: dict
    complete_batch_sha256: str
    worker_id: object
    worker_pid: int
    worker_rng_sha256: str
    raw_image_bytes: int
    wire_image_bytes: int
    pack_wall_seconds: float


@dataclass(frozen=True)
class AttestedCollate:
    original_collate: object

    def __call__(self, samples):
        batch = self.original_collate(samples)
        before = rng_digest()
        full_digest = digest(batch)
        started = time.monotonic()
        packed = _replace_image(batch, encode_image, packed=True)
        elapsed = time.monotonic() - started
        if before != rng_digest():
            raise ValueError('transport or digest changed worker RNG')
        packet = packed['img'].data[0]
        info = get_worker_info()
        return BatchEnvelope(packed, full_digest, None if info is None else info.id,
                             os.getpid(), before, packet.raw_bytes, len(packet.payload), elapsed)


def decode_envelope(envelope):
    if type(envelope) is not BatchEnvelope:
        raise ValueError('missing original complete-batch attestation')
    before = rng_digest()
    restored = _replace_image(envelope.packed_batch, decode_image, packed=False)
    if digest(restored) != envelope.complete_batch_sha256:
        raise ValueError('complete batch bytes or layout changed in worker transport')
    if before != rng_digest():
        raise ValueError('decode or digest changed parent RNG')
    return restored


def read_own_memory():
    # Read-only diagnostics, no resource limits, process signals or GPU access.
    row = {'pid': os.getpid(), 'process_cpu_seconds': time.process_time()}
    for key, path in [('process_status', '/proc/self/status'),
                      ('host_meminfo', '/proc/meminfo')]:
        p = Path(path)
        if p.is_file():
            wanted = ('VmRSS:', 'VmHWM:', 'Threads:', 'MemAvailable:', 'SwapFree:')
            row[key] = [x for x in p.read_text().splitlines() if x.startswith(wanted)]
    cg = Path('/proc/self/cgroup')
    if cg.is_file():
        for line in cg.read_text().splitlines():
            if line.startswith('0::'):
                root = Path('/sys/fs/cgroup') / line.split('::', 1)[1].lstrip('/')
                for name in ('memory.current', 'memory.peak', 'memory.events', 'memory.swap.current'):
                    p = root / name
                    if p.is_file(): row[name] = p.read_text().strip()
    from readonly_memory_attribution import self_snapshot
    row['PSS_USS_own_process'] = self_snapshot()
    stat = Path('/sys/fs/cgroup/memory.stat')
    try: row['memory.stat'] = stat.read_text()
    except OSError as exc: row['memory.stat'] = {'unavailable': str(exc)}
    return row


class AttestedIterator:
    def __init__(self, original, emit):
        self.original = original
        self.emit = emit
        self.count = 0

    def __iter__(self): return self

    def __len__(self): return len(self.original)

    def __next__(self):
        # Original prefetch/sampler work happens before the RNG-neutral decode.
        envelope = next(self.original)
        start = time.monotonic()
        batch = decode_envelope(envelope)
        self.count += 1
        self.emit({'phase': 'native_complete_batch_transport_verified',
                   'delivered_batches': self.count,
                   'complete_batch_sha256': envelope.complete_batch_sha256,
                   'worker_id': envelope.worker_id, 'worker_pid': envelope.worker_pid,
                   'worker_rng_sha256': envelope.worker_rng_sha256,
                   'worker_transport_rng_unchanged': True,
                   'parent_decode_rng_unchanged': True,
                   'raw_image_bytes': envelope.raw_image_bytes,
                   'wire_image_bytes': envelope.wire_image_bytes,
                   'worker_pack_wall_seconds': envelope.pack_wall_seconds,
                   'decode_and_complete_digest_wall_seconds': time.monotonic() - start,
                   'memory': read_own_memory()})
        return batch


class NativeAttestedLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        original_collate = kwargs.get('collate_fn')
        init = kwargs.get('worker_init_fn')
        sampler = kwargs.get('batch_sampler')
        if (kwargs.get('num_workers') != 24 or kwargs.get('pin_memory') is not False
                or kwargs.get('prefetch_factor', 2) != 2
                or kwargs.get('persistent_workers', False) is not False
                or not callable(original_collate)
                or getattr(sampler, 'batch_size', None) != 6
                or getattr(sampler, 'world_size', None) != 8
                or getattr(init, 'keywords', {}).get('num_workers') != 24
                or getattr(init, 'keywords', {}).get('seed') != 1337):
            raise ValueError('original8-rank batch6 workers24 prefetch2 seed1337 contract required')
        self.transport_rank = getattr(sampler, 'rank', None)
        if self.transport_rank not in range(8) or init.keywords.get('rank') != self.transport_rank:
            raise ValueError('original sampler/worker rank binding differs')
        kwargs = dict(kwargs)
        kwargs['collate_fn'] = AttestedCollate(original_collate)
        super().__init__(*args, **kwargs)

    def __iter__(self):
        if int(os.environ['RANK']) != self.transport_rank or int(os.environ['WORLD_SIZE']) != 8:
            raise ValueError('actual native distributed rank differs from original sampler')
        root = Path(os.environ['QUALIFICATION_OUTPUT']).resolve(strict=True)
        path = root / ('transport-rank-%d.jsonl' % self.transport_rank)
        # This one-step qualification has exactly one iterator. Never overwrite evidence.
        with path.open('x') as f:
            f.write(json.dumps({'phase': 'native_original_loader_iterator_begin',
                'rank': self.transport_rank, 'workers': self.num_workers,
                'prefetch': self.prefetch_factor, 'batch': self.batch_sampler.batch_size,
                'at_epoch': time.time(), 'memory': read_own_memory()}) + '\n')
        def emit(record):
            record = dict(record, rank=self.transport_rank, at_epoch=time.time())
            with path.open('a') as stream: stream.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
        original = super().__iter__()
        workers = getattr(original, '_workers', None)
        if workers is None or len(workers) != 24 or any(not p.is_alive() for p in workers):
            raise ValueError('24 original worker processes not all alive at iterator admission')
        emit({'phase': 'native_original24_workers_started',
              'worker_pids': [p.pid for p in workers], 'memory': read_own_memory()})
        return AttestedIterator(original, emit)


def bind_original_native_builder(original):
    base = Path(__file__).resolve().parent
    for name, expected in [('lossless_image_loader.py', CODEC_SHA),
                           ('compare_frozen_pipeline_boundary.py', BOUNDARY_SHA)]:
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError('qualified source identity changed: ' + name)
    if hashlib.sha256(Path(inspect.getsourcefile(original)).read_bytes()).hexdigest() != AUTHOR_BUILDER_SHA:
        raise ValueError('original author builder identity changed')
    if original.__globals__.get('DataLoader') is not DataLoader:
        raise ValueError('original DataLoader symbol replaced')
    ns = dict(original.__globals__)
    ns['DataLoader'] = NativeAttestedLoader
    bound = types.FunctionType(original.__code__, ns, original.__name__,
                               original.__defaults__, original.__closure__)
    bound.__kwdefaults__ = original.__kwdefaults__
    return bound


def bind_fused_dataset(dataset):
    """Bind the already byte-qualified prefix before any original worker forks."""
    from fused_prefix import SourceBoundFusedImagePrefix, SOURCE_SHA
    source = Path(__file__).resolve().parent / 'fused_prefix.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != FUSED_PREFIX_SHA:
        raise ValueError('qualified fused prefix source identity changed')
    transforms = dataset.pipeline.transforms
    if type(transforms) is not list or len(transforms) < 2:
        raise ValueError('original Compose prefix required')
    before = rng_digest()
    fused = SourceBoundFusedImagePrefix(*transforms[:2])
    replacement = [fused] + transforms[2:]
    if any(a is not b for a,b in zip(replacement[1:],transforms[2:])):
        raise ValueError('downstream transform identity changed')
    if before != rng_digest():
        raise ValueError('prefix binding changed RNG')
    dataset.pipeline.transforms = replacement
    return dataset, dict(kind='frozen_Linux_qualified_fused_image_prefix_v1',
        source_sha256=FUSED_PREFIX_SHA, original_source_SHA=dict(SOURCE_SHA),
        prior_Linux_pair_task='7132a4e2b01c4eb69871ce4d6c983aa8',
        prior_complete_Linux_pair_proof_sha256=FUSED_PAIR_PROOF_SHA,
        original_prefix_names=[type(x).__name__ for x in transforms[:2]],
        original_transform_count=len(transforms),
        downstream_transform_count=len(transforms)-2,
        downstream_transform_objects_preserved=True,
        binding_RNG_unchanged=True, model_or_optimizer_modified=False)

FUSED_PREFIX_SHA = 'fddf67c9e401e658da0c91dfeb54802b82aa484856f10c45f03c9777b99f53ec'
FUSED_PAIR_PROOF_SHA = 'b793ba97122368d747b942ab2fc4544bdfdb422b0e2552a4b31e0be4c693dd08'
