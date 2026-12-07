"""Local-only lossless payload feasibility on real images, with synthetic photometry.

This is not the frozen mmcv training pipeline, a DataLoader change, or an OOM fix.
"""
from pathlib import Path
import hashlib
import importlib.util
import io
import json
import statistics
import tarfile
import time
import zlib

import numpy as np
from PIL import Image

D = Path(__file__).resolve().parent
REF = D / 'deferred-float32-real-image-boundary-comparison.json'
SOURCE = D / 'compare_deferred_float32_boundary.py'
OUT = D / 'lossless-image-payload-local-feasibility.json'
EXPECTED = '1e89aa70cb6b109df2286a72ac200cd8629fbec73429ef58426213bed8368cf5'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(raw, shuffled):
    if shuffled:
        raw = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4).T.copy().tobytes()
    return zlib.compress(raw, level=1)


def decode(compressed, shuffled):
    raw = zlib.decompress(compressed)
    if shuffled:
        raw = np.frombuffer(raw, dtype=np.uint8).reshape(4, -1).T.copy().tobytes()
    return raw


def main():
    assert not OUT.exists()
    ref_bytes = REF.read_bytes()
    assert digest(ref_bytes) == EXPECTED
    ref = json.loads(ref_bytes)
    assert digest(SOURCE.read_bytes()) == ref['entry_sha256']
    spec = importlib.util.spec_from_file_location('frozen_boundary_comparison', SOURCE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.sha(m.LOADING) == ref['frozen_loader_sha256']
    assert m.sha(m.AUGMENT) == ref['frozen_resize_sha256']
    manifest = json.loads(m.MANIFEST.read_bytes())
    archive = Path(manifest['archive'])
    assert archive.stat().st_size == manifest['bytes'] == 1312972800
    assert manifest['sha256'] == ref['input_archive_sha256']
    before = archive.stat()
    samples = []
    with tarfile.open(archive, 'r:') as tar:
        for record in ref['samples']:
            member = tar.getmember(record['member'])
            raw_image = tar.extractfile(member).read()
            assert len(raw_image) == record['member_bytes']
            assert digest(raw_image) == record['member_sha256']
            with Image.open(io.BytesIO(raw_image)) as im:
                pixels = np.asarray(im.convert('RGB'))
            result, _, _ = m.run_boundary(pixels, 'original', True, record['augmentation'])
            resized = np.ascontiguousarray(result['img'][0])
            assert resized.dtype == np.float32 and resized.shape == (544, 960, 3)
            # This is deliberately a synthetic stand-in, not mmcv photometric
            # distortion or original normalization; it keeps the data in float32.
            simulated = ((resized + np.float32(11.25)) * np.float32(0.91)
                         - np.array([123.675, 116.28, 103.53], dtype=np.float32))
            simulated = np.ascontiguousarray(simulated / np.array([58.395, 57.12, 57.375], dtype=np.float32))
            for variant, image in [('resized_only', resized), ('synthetic_photometry_normalization', simulated)]:
                raw = image.tobytes(order='C')
                assert len(raw) == 6266880
                for shuffled in (False, True):
                    enc_times, dec_times, encoded_lengths = [], [], []
                    for _ in range(3):
                        start = time.perf_counter()
                        coded = encode(raw, shuffled)
                        enc_times.append(time.perf_counter() - start)
                        start = time.perf_counter()
                        restored = decode(coded, shuffled)
                        dec_times.append(time.perf_counter() - start)
                        assert restored == raw
                        encoded_lengths.append(len(coded))
                    samples.append({'member': record['member'], 'variant': variant,
                                    'encoding': 'byteplane_shuffle+zlib1' if shuffled else 'zlib1',
                                    'raw_bytes': len(raw), 'compressed_bytes': encoded_lengths[0],
                                    'byte_exact': True,
                                    'compress_median_seconds': statistics.median(enc_times),
                                    'decompress_median_seconds': statistics.median(dec_times)})
    after = archive.stat()
    assert (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    report = {'kind': 'local_non_deployed_lossless_payload_feasibility_only',
              'script_sha256': digest(Path(__file__).read_bytes()), 'source_report_sha256': EXPECTED,
              'sample_images': 6, 'cases': samples,
              'input_scope': 'Pillow RGB and frozen resize; brightness, contrast and normalization are synthetic. Original mmcv/OpenCV photometric stages are not executed.',
              'runtime_scope': 'Mac CPU, zlib1, three repeats; not Linux DataLoader, shared memory or an optimizer step.',
              'original_pipeline_or_queue_bitwise_parity_proven': False,
              'actual_192_worker_peak_memory_measured': False, 'training_admitted': False,
              'code_installed_or_remote_task_started': False}
    with OUT.open('x') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'output': str(OUT), 'sha256': digest(OUT.read_bytes()), 'case_count': len(samples)}))


if __name__ == '__main__':
    main()
