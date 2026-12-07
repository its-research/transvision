"""Stage a whole-sequence cluster draw for the unchanged native backend.

This preparation helper does not admit predictions or execute metrics. Its
caller must first qualify the complete original nine-sequence prediction/GT
cohort and bind every input byte. Repeated sequences get distinct native slots.
"""
import hashlib
import json
from pathlib import Path
import shutil

GT = Path('AB3DMOT/scripts/KITTI/v2v4real_val_label')
PRED = Path('AB3DMOT/results/v2v4real/rbf_vehicle/data_0')
SEQMAP = Path('AB3DMOT/scripts/KITTI/v2v4real_val_evaluate_tracking.seqmap.val')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_source(base, input_hashes):
    required = [SEQMAP] + [role / f'{i:04d}.txt' for role in (GT, PRED) for i in range(9)]
    if set(input_hashes) != {str(p) for p in required}:
        raise ValueError('complete source sequence-map and prediction/GT byte bindings required')
    for relative in required:
        path = base / relative
        if not path.is_file() or path.is_symlink() or digest(path) != input_hashes[str(relative)]:
            raise ValueError('source bytes differ: ' + str(path))
    return required


def snapshot_native_inputs(base, snapshot, input_hashes):
    base, snapshot = Path(base), Path(snapshot)
    required = verified_source(base, input_hashes)
    snapshot.mkdir(parents=True, exist_ok=False)
    for relative in required:
        destination = snapshot / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / relative, destination)
        destination.chmod(0o444)
    verified_source(base, input_hashes)
    verified_source(snapshot, input_hashes)


def materialize(base, output, indices, input_hashes, *, link_objects=False):
    base, output = Path(base), Path(output)
    indices = list(indices)
    if len(indices) != 9 or any(type(i) is not int or not 0 <= i < 9 for i in indices):
        raise ValueError('exactly nine whole-sequence integer draws required')
    if output.exists() or output.is_symlink():
        raise ValueError('fresh output required')
    required = verified_source(base, input_hashes)
    if link_objects and any((base / p).stat().st_mode & 0o222 for p in required):
        raise ValueError('shared native input snapshot must be read-only')
    mapping = (base / SEQMAP).read_text().splitlines()
    if len(mapping) != 9 or [row.split()[0] for row in mapping] != [f'{i:04d}' for i in range(9)]:
        raise ValueError('complete original native sequence order required')
    output.mkdir(parents=True)
    records, new_map = [], []
    for slot, original in enumerate(indices):
        fields = mapping[original].split()
        fields[0] = f'{slot:04d}'
        new_map.append(' '.join(fields))
        for role in (GT, PRED):
            source = base / role / f'{original:04d}.txt'
            target = output / role / f'{slot:04d}.txt'
            target.parent.mkdir(parents=True, exist_ok=True)
            if link_objects:
                target.hardlink_to(source)
            else:
                with target.open('xb') as stream:
                    stream.write(source.read_bytes())
            if digest(target) != input_hashes[str(role / f'{original:04d}.txt')]:
                raise ValueError('staged sequence bytes differ')
            records.append({'slot': slot, 'original_sequence': original,
                            'role': str(role), 'sha256': digest(target)})
    target = output / SEQMAP
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x') as stream:
        stream.write('\n'.join(new_map) + '\n')
    for relative in required:
        if digest(base / relative) != input_hashes[str(relative)]:
            raise ValueError('source changed during staging')
    receipt = {'kind': 'native_whole_sequence_cluster_draw_staging_v1',
               'indices': indices, 'input_hashes': input_hashes, 'copies': records,
               'draw_seqmap_sha256': digest(target), 'original_object_rows_unchanged': True,
               'native_evaluation_executed': False, 'prediction_acceptance': False}
    if link_objects:
        receipt['object_storage'] = 'private_readonly_snapshot_hardlinks'
    with (output / 'cluster-draw-staging.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    return receipt
