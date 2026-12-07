"""Write and verify ordered native bootstrap draw blocks for a single cohort."""
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np

NATIVE_METRICS = ('AMOTA', 'AMOTP', 'sAMOTA')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def execution_binding(job, runtime_sha256):
    fields = ('canonical_method','canonical_group','native_input_set_sha256','shared_draw_plan_sha256')
    pins = {k:job[k] for k in fields}
    pins['runtime_sha256'] = runtime_sha256
    return sha(json.dumps(pins,sort_keys=True).encode())


def write_block(output, draws, first_draw, metrics, binding):
    """Store each result with its frozen absolute draw index and sequence order."""
    if type(first_draw) is not int or first_draw < 0:
        raise ValueError('nonnegative draw start required')
    if (not isinstance(metrics,np.ndarray) or metrics.ndim != 2 or metrics.shape[1] != len(NATIVE_METRICS)
            or metrics.dtype != np.float64 or not len(metrics) or not np.isfinite(metrics).all()):
        raise ValueError('complete binary64 AMOTA, AMOTP and sAMOTA rows required')
    last = first_draw + len(metrics)
    if last > len(draws):
        raise ValueError('draw block is outside the frozen plan')
    path = Path(output)
    with path.open('xb') as stream:
        np.savez(stream, ids=np.arange(first_draw,last,dtype=np.int64),
                 sequences=draws[first_draw:last], metrics=metrics,
                 execution=np.frombuffer(bytes.fromhex(binding),dtype=np.uint8))
    return {'path':str(path), 'sha256':sha(path.read_bytes()), 'first_draw':first_draw,
            'stop_draw':last}


def read_block(draws, record, binding):
    """Independently reopen a published block before the other ranges finish."""
    reference = np.random.Generator(np.random.PCG64(1337)).integers(
        0, 9, (10000, 9), dtype=np.int64)
    if not isinstance(draws,np.ndarray) or draws.dtype != np.int64 or not np.array_equal(draws,reference):
        raise ValueError('expected the full frozen plan of 10,000 nine-slot draws')
    start,stop = record['first_draw'],record['stop_draw']
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(draws):
        raise ValueError('draw block is outside the frozen plan')
    raw = Path(record['path']).read_bytes()
    if sha(raw) != record['sha256']:
        raise ValueError('audited draw block bytes changed')
    with np.load(BytesIO(raw),allow_pickle=False) as block:
        if sorted(block.files) != ['execution','ids','metrics','sequences']:
            raise ValueError('unexpected stored draw fields')
        ids,seq,metrics = block['ids'],block['sequences'],block['metrics']
        execution = block['execution']
    if execution.dtype != np.uint8 or execution.shape != (32,) or execution.tobytes().hex() != binding:
        raise ValueError('draw block belongs to a different cohort, runtime or work plan')
    if (ids.dtype != np.int64 or not np.array_equal(ids,np.arange(start,stop,dtype=np.int64))
            or seq.dtype != np.int64 or not np.array_equal(seq,draws[start:stop])):
        raise ValueError('stored draw indices or sequence order differ')
    if (metrics.dtype != np.float64 or metrics.shape != (stop-start,len(NATIVE_METRICS))
            or not np.isfinite(metrics).all()):
        raise ValueError('invalid native draw result matrix')
    return metrics


def assemble(draws, blocks, binding):
    """Restore a complete draw stream, rejecting missing ranges and overlap."""
    if not blocks:
        raise ValueError('at least one audited draw block is required')
    rows = np.empty((10000,len(NATIVE_METRICS)),dtype=np.float64)
    verified = 0
    for record in sorted(blocks,key=lambda r:r['first_draw']):
        start,stop = record['first_draw'],record['stop_draw']
        if type(start) is not int or type(stop) is not int or start != verified:
            raise ValueError('draw blocks overlap or have a gap')
        rows[start:stop] = read_block(draws, record, binding)
        verified = stop
    if verified != len(rows):
        raise ValueError('incomplete coverage of frozen draws')
    return rows
