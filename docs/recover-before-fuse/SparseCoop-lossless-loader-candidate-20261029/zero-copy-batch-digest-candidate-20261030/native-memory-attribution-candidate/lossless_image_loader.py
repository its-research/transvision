"""Undeployed image-only transport candidate; no change to sampling or numerics.

The original mmcv collate runs first in each original worker. Only its final
contiguous CPU float32 image tensor is encoded. The parent reconstructs its
exact bytes before exposing the original DataContainer to the model. Other
batch fields, worker seeds, batch sampler, worker count and prefetch stay intact.
This module is not evidence of original Linux eight-rank/optimizer qualification.
"""
from dataclasses import dataclass
import copy
import hashlib
import inspect
import json
import math
from pathlib import Path
import types
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader
from mmcv.parallel import DataContainer

AUTHOR_BUILDER_SHA = '34bc29c469370eb88c8ae4ae9fb6f857a26bc014de92664bb6def26005ddaecc'
CHUNK = 1024 * 1024


@dataclass(frozen=True)
class ImagePayload:
    shape: tuple
    strides: tuple
    raw_bytes: int
    sha256: str
    codec: str
    payload: bytes
    metadata_sha256: str


def _metadata_digest(shape, strides, raw_bytes, raw_sha, codec, payload_bytes):
    header = [shape, strides, raw_bytes, raw_sha, codec, payload_bytes,
              np.dtype(np.float32).str]
    return hashlib.sha256(json.dumps(header, separators=(',', ':')).encode()).hexdigest()


def encode_image(tensor):
    if (type(tensor) is not torch.Tensor or tensor.device.type != 'cpu'
            or tensor.dtype != torch.float32 or tensor.requires_grad
            or not tensor.is_contiguous() or tensor.storage_offset() != 0):
        raise ValueError('only original contiguous non-grad CPU float32 image tensors')
    array = tensor.numpy()
    raw = memoryview(array).cast('B')
    compressed = zlib.compress(raw, level=1)
    codec, payload = ('zlib1', compressed) if len(compressed) < len(raw) else ('raw', bytes(raw))
    shape, strides = tuple(tensor.shape), tuple(tensor.stride())
    digest = hashlib.sha256(raw).hexdigest()
    metadata = _metadata_digest(shape, strides, len(raw), digest, codec, len(payload))
    return ImagePayload(shape, strides, len(raw), digest, codec, payload, metadata)


def decode_image(packet):
    if type(packet) is not ImagePayload:
        raise ValueError('expected versioned local ImagePayload')
    if (not isinstance(packet.shape, tuple) or not packet.shape
            or any(type(v) is not int or v <= 0 for v in packet.shape)
            or packet.raw_bytes != math.prod(packet.shape) * 4
            or type(packet.payload) is not bytes):
        raise ValueError('invalid shape or byte extent')
    if packet.metadata_sha256 != _metadata_digest(packet.shape, packet.strides,
            packet.raw_bytes, packet.sha256, packet.codec, len(packet.payload)):
        raise ValueError('image layout/extent metadata identity changed')
    raw = bytearray(packet.raw_bytes)
    if packet.codec == 'raw':
        if len(packet.payload) != len(raw):
            raise ValueError('raw payload length mismatch')
        raw[:] = packet.payload
    elif packet.codec == 'zlib1':
        decoder = zlib.decompressobj()
        written = 0
        for offset in range(0, len(packet.payload), 65536):
            pending = packet.payload[offset:offset + 65536]
            while pending:
                chunk = decoder.decompress(pending, min(CHUNK, len(raw) - written + 1))
                if written + len(chunk) > len(raw):
                    raise ValueError('decoded extent exceeds registered image bytes')
                raw[written:written + len(chunk)] = chunk
                written += len(chunk)
                pending = decoder.unconsumed_tail
                if decoder.unused_data:
                    raise ValueError('trailing compressed image data')
        if not decoder.eof or written != len(raw):
            raise ValueError('incomplete compressed image')
    else:
        raise ValueError('unrecognized image codec')
    if hashlib.sha256(raw).hexdigest() != packet.sha256:
        raise ValueError('image bytes do not match original SHA256')
    array = np.frombuffer(raw, dtype=np.float32).reshape(packet.shape)
    result = torch.from_numpy(array)
    if tuple(result.stride()) != packet.strides:
        raise ValueError('original tensor layout not reproduced')
    return result


def _replace_image(batch, convert, packed):
    if type(batch) is not dict or type(batch.get('img')) is not DataContainer:
        raise ValueError('expected original dict with mmcv image DataContainer')
    container = batch['img']
    if container.cpu_only or not container.stack or type(container.data) is not list:
        raise ValueError('unexpected image DataContainer contract')
    if len(container.data) != 1:
        raise ValueError('original distributed one-device collated image expected')
    values = [convert(value) for value in container.data]
    output = batch.copy()
    replacement = copy.copy(container)
    replacement._data = values
    output['img'] = replacement
    # All original non-image leaves and DataContainer attributes remain untouched.
    for name, value in container.__dict__.items():
        if name != '_data' and replacement.__dict__[name] is not value:
            raise ValueError('DataContainer attribute changed')
    return output


@dataclass(frozen=True)
class ImageTransportCollate:
    original_collate: object

    def __call__(self, samples):
        return _replace_image(self.original_collate(samples), encode_image, packed=True)


class _DecodedIterator:
    def __init__(self, original):
        self.original = original

    def __iter__(self):
        return self

    def __next__(self):
        return _replace_image(next(self.original), decode_image, packed=False)

    def __len__(self):
        return len(self.original)


class LosslessImageDataLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        # The frozen author builder provides these explicit arguments.
        if kwargs.get('pin_memory') is not False or not callable(kwargs.get('collate_fn')):
            raise ValueError('original pin_memory=False and original collate required')
        kwargs = dict(kwargs)
        kwargs['collate_fn'] = ImageTransportCollate(kwargs['collate_fn'])
        super().__init__(*args, **kwargs)

    def __iter__(self):
        # super().__iter__ performs exactly the original prefetch and sampler work.
        return _DecodedIterator(super().__iter__())


def bind_original_builder(original):
    path = Path(inspect.getsourcefile(original))
    if hashlib.sha256(path.read_bytes()).hexdigest() != AUTHOR_BUILDER_SHA:
        raise ValueError('author builder source changed')
    if original.__globals__.get('DataLoader') is not DataLoader:
        raise ValueError('original DataLoader symbol differs')
    namespace = dict(original.__globals__)
    namespace['DataLoader'] = LosslessImageDataLoader
    bound = types.FunctionType(original.__code__, namespace, original.__name__,
                               original.__defaults__, original.__closure__)
    bound.__kwdefaults__ = original.__kwdefaults__
    return bound
