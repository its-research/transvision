"""Read-only, single-process object-layout analysis of the original metadata.

This is not a measurement of Linux fork/COW, worker PSS, training, or an OOM
fix. Pickle loading is restricted to the three known NumPy globals.
"""
from collections import Counter, defaultdict
import argparse
import datetime
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import platform
import resource
import sys
import tracemalloc

import numpy as np

BASE = Path('/Volumes/Data/test/recover-before-fuse')
STAGING = BASE / 'SparseCoop-runtime-restoration-20261024/model-admission-input-staging-20261024.json'
AUDIT = BASE / 'SparseCoop-runtime-restoration-20261024/ubuntu26-2-eight-card/memory-diagnostic-candidate/original-loader-memory-and-RNG-contract-audit-20261025.json'
SOURCE = BASE / 'SparseCoop-runtime-restoration-20261024/author-source/projects/mmdet3d_plugin/datasets/v2x_seq_spd_dataset.py'
HERE = Path(__file__).resolve().parent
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


def descendants(value):
    if type(value) is dict:
        return tuple(value.keys()) + tuple(value.values())
    if type(value) in (list, tuple, set, frozenset):
        return tuple(value)
    if isinstance(value, np.ndarray):
        result = [value.base] if value.base is not None else []
        if value.dtype.hasobject:
            result.extend(value.flat)
        return tuple(result)
    if isinstance(value, memoryview):
        return (value.obj,)
    return ()


def footprint(root):
    stack, seen = [root], set()
    objects, sizes = Counter(), Counter()
    array_nbytes = owning_array_nbytes = 0
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        kind = type(obj).__module__ + '.' + type(obj).__qualname__
        objects[kind] += 1
        sizes[kind] += sys.getsizeof(obj)
        if isinstance(obj, np.ndarray):
            array_nbytes += obj.nbytes
            if obj.base is None:
                owning_array_nbytes += obj.nbytes
        stack.extend(descendants(obj))
    return {'unique_objects': len(seen), 'sys_getsizeof_total_bytes': sum(sizes.values()),
            'object_counts_by_type': dict(objects.most_common()),
            'sys_getsizeof_bytes_by_type': dict(sizes.most_common()),
            'array_logical_nbytes_sum': array_nbytes, 'owning_array_nbytes_sum': owning_array_nbytes}


def mutable_cross_record_aliases(infos):
    owner = {}
    shared = {}
    occurrence = Counter()
    for index, info in enumerate(infos):
        local, stack = set(), [info]
        while stack:
            obj = stack.pop()
            ident = id(obj)
            if ident in local:
                continue
            local.add(ident)
            if type(obj) in (dict, list, set, bytearray) or isinstance(obj, np.ndarray):
                kind = type(obj).__module__ + '.' + type(obj).__qualname__
                first = owner.setdefault(ident, index)
                if first != index:
                    shared[ident] = kind
                    occurrence[kind] += 1
            stack.extend(descendants(obj))
    return {'distinct_mutable_objects_shared_across_records': len(shared),
            'shared_mutable_types': dict(Counter(shared.values())),
            'additional_record_occurrences_by_type': dict(occurrence)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('side', choices=('vehicle-side', 'infrastructure-side'))
    args = ap.parse_args()
    out = HERE / (args.side + '-original-infos-object-layout.json')
    assert not out.exists()
    assert sha(AUDIT) == 'e4f2eb780dc5a8fe674c05c039a3bc02f916608cfcb3460214e05382e3171c41'
    staging = json.loads(STAGING.read_bytes())
    item = next(x for x in staging['sides'] if x['side'] == args.side)['files']['train_metadata']
    path = Path(item['path'])
    assert path.is_file() and not any(x.is_symlink() for x in (path, *path.parents))
    assert path.stat().st_size == item['bytes'] and sha(path) == item['sha256']
    tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    with path.open('rb') as f:
        data = RestrictedUnpickler(f).load()
        assert f.read(1) == b''
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert type(data) is dict and set(data) == {'infos', 'metadata'}
    infos = data['infos']
    assert type(infos) is list and infos and all(type(x) is dict for x in infos)
    assert all('timestamp' in x and 'scene_token' in x for x in infos)
    ordered = sorted(infos, key=lambda x: x['timestamp'])
    assert len(ordered) == len(infos)
    summary = {'at': datetime.datetime.now().astimezone().isoformat(),
               'kind': 'single_process_original_metadata_object_layout_only',
               'side': args.side, 'input_path': str(path), 'input_bytes': item['bytes'],
               'input_sha256': item['sha256'], 'frozen_dataset_source_sha256': sha(SOURCE),
               'author_loader_contract_sha256': sha(AUDIT), 'entry_sha256': sha(Path(__file__)),
               'Python': sys.version, 'NumPy': np.__version__, 'platform': platform.platform(),
               'records': len(infos), 'serialized_bytes': item['bytes'],
               'tracemalloc_retained_after_load_bytes': current - baseline,
               'tracemalloc_peak_during_load_bytes': peak - baseline,
               'process_maxrss_native_units': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               'object_graph': footprint(data), 'cross_record_aliases': mutable_cross_record_aliases(infos),
               'sort_matches_original_load_annotations': True,
               'source_and_pickle_globals': sorted([list(x) for x in ALLOWED]),
               'CPU_GPU_RAM_worker_prefetch_config_modified': False, 'model_or_training_executed': False,
               'process_size_is_not_Linux_worker_PSS_or_COW': True,
               'minimum_sufficient_training_RAM_not_proven': True, 'actual_OOM_cause_not_proven': True,
               'full_SparseCoop_runtime_admitted': False}
    assert sha(path) == item['sha256']
    with out.open('x') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(json.dumps({'side': args.side, 'report': str(out), 'sha256': sha(out),
                      'records': len(infos), 'serialized_bytes': item['bytes'],
                      'traced_retained': summary['tracemalloc_retained_after_load_bytes'],
                      'graph_bytes': summary['object_graph']['sys_getsizeof_total_bytes'],
                      'cross_record_mutable_aliases': summary['cross_record_aliases']['distinct_mutable_objects_shared_across_records']}))


if __name__ == '__main__':
    main()
