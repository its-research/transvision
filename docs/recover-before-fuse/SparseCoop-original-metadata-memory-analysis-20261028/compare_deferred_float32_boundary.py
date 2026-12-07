"""Local, non-deployed SparseCoop image-load/resize boundary comparison.

The candidate avoids one transient float32 copy only when the next frozen
resize step will immediately cast a uint8 image back to uint8. This file does
not install a patch or execute the original Linux training or loader workers.
"""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import importlib
import io
import json
import pickle
import random
import statistics
import sys
import tarfile
import time
import tracemalloc

import numpy as np
from PIL import Image, __version__ as pillow_version

BASE = Path('/Volumes/Data/test/recover-before-fuse')
ROOT = BASE / 'SparseCoop-runtime-restoration-20261024'
AUTHOR = ROOT / 'author-source'
SOURCES = ROOT / 'native-build-inputs.json'
MANIFEST = ROOT / 'native-model-inputs-20261024-manifest.json'
STAGING = ROOT / 'model-admission-input-staging-20261024.json'
LOADING = AUTHOR / 'projects/mmdet3d_plugin/datasets/pipelines/loading.py'
AUGMENT = AUTHOR / 'projects/mmdet3d_plugin/datasets/pipelines/augment.py'
VEH_CONFIG = AUTHOR / 'projects/configs/V2X-Seq-SPD-2hz/vehicle-side/sparsecoop_v1-1_r50_544x960_bs6x8_800e.py'
SAMPLER = AUTHOR / 'projects/mmdet3d_plugin/datasets/samplers/group_in_batch_sampler.py'
OUT = Path(__file__).resolve().parent / 'deferred-float32-real-image-boundary-comparison.json'
ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy', 'ndarray'), ('numpy', 'dtype')}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError('unapproved global ' + module + '.' + name)
        return getattr(importlib.import_module(module), name)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def namespace_class(path, name, namespace, patch_loader=False):
    tree = ast.parse(path.read_text())
    cls = copy.deepcopy(next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == name))
    cls.decorator_list = []
    if patch_loader:
        call = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '__call__')
        matches = [x for x in ast.walk(call) if isinstance(x, ast.If) and ast.unparse(x.test) == 'self.to_float32']
        assert len(matches) == 1 and len(matches[0].body) == 1
        assert ast.unparse(matches[0].body[0]) == 'img = img.astype(np.float32)'
        matches[0].test = ast.parse("self.to_float32 and not (results.get('aug_config') is not None and img.dtype == np.uint8)", mode='eval').body
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[name]


def equal(left, right):
    assert type(left) is type(right)
    if isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and left.shape == right.shape and left.strides == right.strides
        assert np.array_equal(left, right, equal_nan=True)
    elif type(left) is dict:
        assert list(left) == list(right)
        for key in left:
            equal(left[key], right[key])
    elif type(left) in (tuple, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal(a, b)
    else:
        assert left == right


def same_numpy_rng(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


class FakeMMCV:
    """Both paths receive identical predecoded image pixels; not an mmcv comparison."""
    def __init__(self, image):
        self.image = image

    def imread(self, name, color_type):
        assert name == 'frozen-sample' and color_type == 'unchanged'
        return self.image.copy()


def run_boundary(image, loader_type, resize_type, aug):
    namespace = {'np': np, 'mmcv': FakeMMCV(image)}
    loader = namespace_class(LOADING, 'LoadMultiViewImageFromFiles', namespace, loader_type == 'candidate')
    resize = namespace_class(AUGMENT, 'ResizeCropFlipImage', {'np': np, 'Image': Image})
    results = {'img_filename': ['frozen-sample'], 'aug_config': copy.deepcopy(aug),
               'lidar2img': [np.eye(4)], 'cam_intrinsic': [np.eye(4)]}
    original_rng, python_rng = np.random.get_state(), random.getstate()
    loaded = loader(to_float32=True)(results)
    intermediate = loaded['img'][0]
    intermediate_dtype, intermediate_bytes = str(intermediate.dtype), intermediate.nbytes
    result = resize()(loaded) if resize_type else loaded
    assert same_numpy_rng(original_rng, np.random.get_state()) and python_rng == random.getstate()
    return result, intermediate_dtype, intermediate_bytes


def measure(image, which, aug):
    tracemalloc.start()
    start, cpu = time.perf_counter(), time.process_time()
    value = run_boundary(image, which, True, aug)
    wall, cpu = time.perf_counter() - start, time.process_time() - cpu
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return value, {'wall_seconds': wall, 'CPU_seconds': cpu, 'tracemalloc_peak_bytes': peak}


def main():
    assert not OUT.exists()
    assert sha(SOURCES) == '783f19020126ea1b6deaa623f0dba5b163858fba592e62fde5df7ca0a019508d'
    source_list = {x['path']: x for x in json.loads(SOURCES.read_bytes())['source_files']}
    for file in (LOADING, AUGMENT, VEH_CONFIG, SAMPLER):
        entry = source_list[str(file.relative_to(AUTHOR))]
        assert file.stat().st_size == entry['bytes'] and sha(file) == entry['sha256']
    train = json.loads(STAGING.read_bytes())
    image_manifest = json.loads(MANIFEST.read_bytes())
    archive = Path(image_manifest['archive'])
    assert archive.stat().st_size == image_manifest['bytes'] == 1312972800
    assert sha(archive) == image_manifest['sha256'] == 'c8197d15891730e4442874cc84cfe9061e726557189eb2663a13c479fc89a0a1'
    archive_stat = archive.stat()
    members = {item['path']: item for item in image_manifest['members']}
    selected = []
    for side in train['sides'][:2]:
        spec = side['files']['train_metadata']
        path = Path(spec['path'])
        assert path.stat().st_size == spec['bytes'] and sha(path) == spec['sha256']
        with path.open('rb') as f:
            data = RestrictedUnpickler(f).load()
            assert f.read(1) == b''
        infos = sorted(data['infos'], key=lambda x: x['timestamp'])
        for index in (0, len(infos) // 2, len(infos) - 1):
            cams = list(infos[index]['cams'].values())
            assert len(cams) == 1
            member = 'images/' + side['side'] + '/' + cams[0]['data_path']
            assert member in members
            selected.append({'side': side['side'], 'sorted_metadata_index': index, 'member': member,
                             'member_sha256': members[member]['sha256'], 'member_bytes': members[member]['bytes']})
    assert len(selected) == 6 and len({x['member'] for x in selected}) == 6
    output = []
    with tarfile.open(archive, 'r:') as tar:
        for number, spec in enumerate(selected):
            item = tar.getmember(spec['member'])
            assert item.isfile() and item.size == spec['member_bytes']
            compressed = tar.extractfile(item).read()
            assert len(compressed) == item.size and hashlib.sha256(compressed).hexdigest() == spec['member_sha256']
            with Image.open(io.BytesIO(compressed)) as f:
                image = np.asarray(f.convert('RGB'))
            assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
            augment = {'resize': 0.52, 'crop': (0, 0, 960, 544),
                       'flip': bool(number % 2), 'rotate': (-5.4, 0, 5.4)[number % 3]}
            baseline, orig_type, orig_bytes = run_boundary(image, 'original', True, augment)
            candidate, new_type, new_bytes = run_boundary(image, 'candidate', True, augment)
            equal(baseline, candidate)
            assert orig_type == 'float32' and new_type == 'uint8' and orig_bytes == 4 * new_bytes
            original_timings, candidate_timings = [], []
            for _ in range(3):
                _, old = measure(image, 'original', augment)
                _, new = measure(image, 'candidate', augment)
                original_timings.append(old)
                candidate_timings.append(new)
            output.append({**spec, 'decoded_shape': list(image.shape), 'decoded_dtype': str(image.dtype),
                           'augmentation': augment, 'boundary_result_exact': True,
                           'original_intermediate_dtype': orig_type, 'candidate_intermediate_dtype': new_type,
                           'original_intermediate_bytes': orig_bytes, 'candidate_intermediate_bytes': new_bytes,
                           'original_traced_peak_median_bytes': statistics.median(x['tracemalloc_peak_bytes'] for x in original_timings),
                           'candidate_traced_peak_median_bytes': statistics.median(x['tracemalloc_peak_bytes'] for x in candidate_timings),
                           'original_wall_median_seconds': statistics.median(x['wall_seconds'] for x in original_timings),
                           'candidate_wall_median_seconds': statistics.median(x['wall_seconds'] for x in candidate_timings)})
    # The guarded cases must preserve the original loader when no subsequent
    # resize is guaranteed, or when the input is not an 8-bit image.
    fixtures = []
    for name, image, aug in [('no_augmentation', np.arange(36, dtype=np.uint8).reshape(3, 4, 3), None),
                             ('non_uint8', np.arange(36, dtype=np.uint16).reshape(3, 4, 3), {'resize': 1})]:
        a, at, _ = run_boundary(image, 'original', False, aug)
        b, bt, _ = run_boundary(image, 'candidate', False, aug)
        equal(a, b)
        assert at == bt == 'float32'
        fixtures.append(name)
    final_stat = archive.stat()
    assert (archive_stat.st_dev, archive_stat.st_ino, archive_stat.st_size, archive_stat.st_mtime_ns) == (final_stat.st_dev, final_stat.st_ino, final_stat.st_size, final_stat.st_mtime_ns)
    report = {'at': datetime.datetime.now().astimezone().isoformat(),
              'kind': 'local_frozen_loader_resize_boundary_candidate_only',
              'entry_sha256': sha(Path(__file__)), 'source_manifest_sha256': sha(SOURCES),
              'frozen_loader_sha256': sha(LOADING), 'frozen_resize_sha256': sha(AUGMENT),
              'frozen_vehicle_config_sha256': sha(VEH_CONFIG), 'frozen_sampler_sha256': sha(SAMPLER),
              'input_archive_sha256': image_manifest['sha256'], 'original_training_metadata_rechecked': True,
              'python': sys.version, 'numpy': np.__version__, 'pillow': pillow_version,
              'source_edit': 'Single loader if-condition: only defer float32 for uint8 input when aug_config is present.',
              'sample_count': len(output), 'samples': output, 'guarded_fallback_controls': fixtures,
              'frozen_resize_output_and_metadata_exact_for_samples': True, 'numpy_and_python_random_state_unchanged': True,
              'decoder_scope': 'Both paths received the same Pillow-decoded RGB pixels; original mmcv/OpenCV decoding was not tested.',
              'tracemalloc_scope': 'Local Python/NumPy allocations, not Linux cgroup/PSS or peak of 192 workers.',
              'queue_payload_unchanged': True, 'worker_prefetch_batch_and_model_unchanged': True,
              'complete_training_pipeline_or_optimizer_step_parity_proven': False,
              'Linux_original_runtime_parity_proven': False, 'OOM_fixed_or_training_admitted': False,
              'patch_installed_or_remote_task_started': False}
    with OUT.open('x') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'report': str(OUT), 'sha256': sha(OUT), 'samples': len(output),
                      'sample0_original_traced_peak': output[0]['original_traced_peak_median_bytes'],
                      'sample0_candidate_traced_peak': output[0]['candidate_traced_peak_median_bytes']}))


if __name__ == '__main__':
    main()
