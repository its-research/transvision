"""Linux CLI for the frozen teacher verifier; does not grant resource admission."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-bundle', type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != 'linux':
        parser.error('Numerical execution requires the admitted Linux environment')
    entry = args.runtime.resolve() / 'verify_portable_sequence_targets_candidate.py'
    if hashlib.sha256(entry.read_bytes()).hexdigest() != '09fe0ce2964b578cc502161ad6e06ed1a12a1295e69ebd9c6e953cec4bf7c362':
        parser.error('Frozen verifier SHA mismatch')
    if args.output.exists():
        parser.error('Preserve existing outputs; use a fresh admitted directory')
    sys.path.insert(0, str(entry.parent))
    spec = importlib.util.spec_from_file_location('frozen_teacher_verifier', entry)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.verify_collected_sequence(args.collection, args.sequence, args.output,
                                    reference_bundle=args.reference_bundle)


if __name__ == '__main__':
    main()
