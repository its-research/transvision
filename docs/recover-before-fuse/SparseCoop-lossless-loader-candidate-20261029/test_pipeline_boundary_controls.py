"""Local integrity controls for the undeployed Linux boundary checker."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'test-support'))
sys.dont_write_bytecode = True
import numpy as np
import torch
from mmcv.parallel import DataContainer as DC, collate
import compare_frozen_pipeline_boundary as c


def main():
    passed = []
    def accept(name, condition):
        assert condition, name
        passed.append(name)
    def rejects(name, fn):
        try:
            fn()
        except (ValueError, TypeError):
            passed.append(name)
        else:
            raise AssertionError('failed to reject: ' + name)

    for name in ['lossless_image_loader.py', 'compare_frozen_pipeline_boundary.py']:
        ast.parse((HERE / name).read_text(), feature_version=(3, 8))
    accept('Python38_syntax', True)
    accept('codec_current_SHA', c.sha(HERE / 'lossless_image_loader.py') == c.CODEC_SHA)
    source = Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024')
    plan = source / 'ubuntu26-2-eight-card/execution-plan.json'
    accept('original_plan_SHA', c.sha(plan) == c.PLAN_SHA)
    accept('original_manifest_SHA', c.sha(source / 'native-model-inputs-20261024-manifest.json') == c.MANIFEST_SHA)
    frozen = json.loads(plan.read_bytes())
    accept('all132_original_author_files_current_bytes', c.verify_files(source / 'author-source', frozen['source_files']) == 132)

    a = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    accept('tensor_shape_detected', c.digest(a) != c.digest(a.reshape(4)))
    accept('tensor_stride_detected', c.digest(a) != c.digest(a.t().contiguous().t()))
    changed = a.clone(); changed[0, 0] = -0.0
    accept('signed_zero_bit_detected', c.digest(a) != c.digest(changed))
    accept('dtype_detected', c.digest(a) != c.digest(a.double()))
    accept('dictionary_order_detected', c.digest({'a': 1, 'b': 2}) != c.digest({'b': 2, 'a': 1}))
    accept('list_tuple_detected', c.digest([1, 2]) != c.digest((1, 2)))
    accept('DataContainer_flags_detected', c.digest(DC(a, stack=True)) != c.digest(DC(a, stack=False)))
    accept('object_array_values_no_pointer_hash', c.digest(np.array(['a', 2], dtype=object)) == c.digest(np.array(['a', 2], dtype=object)))
    rejects('opaque_objects_rejected', lambda: c.digest(object()))
    fixture = np.load(HERE / 'six-real-resized-image-fixtures.npy', mmap_mode='r', allow_pickle=False)
    samples = [{'img': DC(torch.from_numpy(fixture[i].copy()), stack=True),
                'img_metas': DC({'sample_idx': str(i), 'T_global': np.eye(4),
                                'instance_id': np.array(['car', i], dtype=object)}, cpu_only=True),
                'gt_bboxes_3d': DC(torch.arange(22, dtype=torch.float32).reshape(2, 11)),
                'gt_labels_3d': DC(torch.tensor([0, 2])), 'timestamp': float(i)} for i in range(6)]
    batch = collate(samples, samples_per_gpu=6)
    row = c.compare_batch(batch)
    accept('whole_batch_original_mmcv_control', row['all_fields_and_layout_byte_equal'] and row['RNG_unchanged'] and row['non_image_objects_preserved'])
    altered = copy.deepcopy(batch); altered['gt_labels_3d']._data[0][0][0] = 1
    accept('non_image_label_mutation_detected', c.digest(batch) != c.digest(altered))
    with tempfile.TemporaryDirectory(prefix='member-controls-', dir=HERE) as tmp:
        root = Path(tmp); (root / 'data').write_bytes(b'original')
        spec = {'path': 'data', 'bytes': 8, 'sha256': hashlib.sha256(b'original').hexdigest()}
        accept('member_bytes_pass', c.verify_files(root, [spec]) == 1)
        for label, delta in [('size', {'bytes': 9}), ('hash', {'sha256': '0' * 64}),
                             ('path_escape', {'path': '../data'}), ('missing', {'path': 'absent'})]:
            rejects('member_reject_' + label, lambda delta=delta: c.verify_files(root, [dict(spec, **delta)]))
        rejects('member_reject_duplicate', lambda: c.verify_files(root, [spec, spec]))
    out = {'software_controls_passed': len(passed), 'controls': passed,
           'Linux_full_pipeline_executed': False, 'eight_rank_qualified': False,
           'source_files_current_SHA_passed': 132,
           'entry_sha256': c.sha(HERE / 'compare_frozen_pipeline_boundary.py'),
           'sample_boundary_control': row}
    with (HERE / 'pipeline-boundary-software-controls.json').open('x') as f:
        json.dump(out, f, indent=2); f.write('\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
