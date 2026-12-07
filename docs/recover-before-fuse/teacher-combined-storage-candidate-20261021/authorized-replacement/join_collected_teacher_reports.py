"""Join frozen optimized-teacher reports; metadata only, no training admission."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

PINS = {'check_portable_target_join_candidate.py': '5082c83b96605353eb633385e03ad73e4e95b0a9eaa8c0972205c5b28134741a', 'collect_sequences.py': '09818a7cb8a0408a9b1b27bb3b9b1bff464ee66a6f7aa50137d150a463c363be', 'combined_binding.py': 'b38876d0c4d623d6f8cadfb4d4001d8d321d038bb322faaf100a80cdc602516c', 'independent-storage-v2/compact_teacher_live_oracle_adapter.py': '3e847f20f3951e8ae79f7fc874157788e0909418eed530c60dffa83ab79070d8', 'independent-storage-v2/compact_teacher_live_reader.py': '5926f1bcd4a2b493040cf0cbc2054be15a77efce560c7f10e67360f4c09616b7', 'independent-storage-v2/factors.py': 'e80e39200dc67dbb836cd0ac78a4dfd580b1cea7ded514889f9397a2f465e9cc', 'independent-storage-v2/frozen_action.py': '671b4e5f38d28efca254888ab47305a8b81bb2b17cb294902cfc2f0cc8b7487a', 'independent-storage-v2/frozen_tree.py': '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8', 'independent-storage-v2/native_rows.py': '9be1b2f98ec1fe84b1ae332dfe9d7a192f259e99d868f1263a0301b3e8ddc8c3', 'independent-storage-v2/oracle.py': '686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78', 'independent-storage-v2/trajectory.py': '6586c45b3256852774aa0929c885ead43ee6225904a4a388d356bbb97ba6711b', 'join_portable_sequence_targets_candidate.py': 'ec2daf78f32109e184de6fa1167b63b8d82df1bcb3e44e835c92b703b2904d13', 'portable-target-join-check-20261021.json': 'e07113cf7851b7579b747b8c80a263003f2cccf04d801de49dcb1a0794de358e', 'portable_sequence_factors_candidate.py': '4d404714c00911f8c9e230562d32073d4a4b9dc9d44aec5fff2f1e6cbb3d4892', 'prepare_target_reference_bundle.py': 'b0798ae667bd72ae6e2bd9c1fcae1aa4f3036285d3e09dea00bc4f93bb8b6fd7', 'relocated_references.py': 'be782da4da0f1325f612a0f4056e0c6ae038324dcc4478e72333e92e01b3a038', 'runtime-source-expectation.json': 'a24c112dd1bf8b9a0b6aaf6f6126c7b3038a245bc44e7ae7bef4a87609bf3e6f', 'submission.json': '04f19a8559c2f595e02b93733f786bf5cb621f303961bd3f6df29ddc58b48c05', 'target-reference-transport-inventory-20261021.json': '7a5b46c1e5acca6596423d8b9a7dab376dd86fb05f64e7c8eca7ad8bcde8b688', 'teacher3407_combined_storage_candidate.py': 'd954d78f9600e9e43281fc25b54ec8b5d510aad6320df6e65bfdbf92d2ca662c', 'verify_portable_sequence_targets_candidate.py': '09fe0ce2964b578cc502161ad6e06ed1a12a1295e69ebd9c6e953cec4bf7c362'}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def check_runtime(root):
    for name, expected in PINS.items():
        path = root / name
        if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
            raise ValueError('ordinary frozen runtime required: ' + name)
        if digest(path) != expected:
            raise ValueError('frozen runtime changed: ' + name)

def main():
    if sys.flags.optimize:
        raise RuntimeError('Frozen assertion-based validators require normal Python execution')
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--reports', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reports = [p.absolute() for p in args.reports]
    if len(reports) != 46 or len(set(reports)) != 46:
        parser.error('exactly46 distinct independent reports required')
    if args.output.exists():
        parser.error('preserve existing output; select a fresh path')
    runtime = args.runtime.absolute()
    check_runtime(runtime)
    sys.path.insert(0, str(runtime))
    verifier = importlib.import_module('verify_portable_sequence_targets_candidate')
    joiner = importlib.import_module('join_portable_sequence_targets_candidate')
    indexes, events = [], []
    common_plan = common_snapshot = None
    seen = set()
    report_hashes = {}
    for path in reports:
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise ValueError('symlink report refused')
        report_hashes[str(path)] = digest(path)
        sequence = json.loads(path.read_bytes())['sequence_id']
        if sequence in seen:
            raise ValueError('duplicate sequence')
        seen.add(sequence)
        record, plan, sequence_events, snapshot = verifier.collection_binding(args.collection, sequence)
        if common_plan is None:
            common_plan, common_snapshot = plan, snapshot
        if (plan, snapshot) != (common_plan, common_snapshot):
            raise ValueError('collection changed during binding')
        indexes.append(record)
        events.extend(sequence_events)
    result = joiner.join_files(reports, indexes=indexes, plan=common_plan,
                              events=events, collection_snapshot=common_snapshot)
    _, final_plan, _, final_snapshot = verifier.collection_binding(args.collection, sequence)
    if (final_plan, final_snapshot) != (common_plan, common_snapshot):
        raise ValueError('collection changed during join')
    if result['priority_training_admitted'] is not False or result['full_teacher_scientific_acceptance'] is not False:
        raise ValueError('unexpected admission promotion')
    if any(digest(Path(p)) != h for p, h in report_hashes.items()):
        raise ValueError('report changed during join')
    check_runtime(runtime)
    result['wrapper_sha256'] = digest(Path(__file__))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'sequences': 46,
                      'events': result['events'], 'priority_training_admitted': False}))

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
