"""Independently exercise the revised branch on archived witnesses before full replay."""
import argparse
import gzip
import json
import tarfile
from pathlib import Path

import numpy as np
import revised_oracle
from parallel_fresh_state import verify_parallel, file_sha256


def check_witnesses(archive):
    count = 0
    with tarfile.open(archive) as tar:
        with gzip.open(tar.extractfile('ci-trigger-witnesses.jsonl.gz'), 'rt') as records:
            for line in records:
                row = json.loads(line)
                assert min(row['frozen_mean'][3:6]) <= 0
                rows = [dict(mean=row[side + '_mean'], covariance=row[side + '_covariance'],
                             state_us=0, node=dict(source_id=i, node_id=i), score=1)
                        for i, side in enumerate(('left', 'right'))]
                result = revised_oracle.fresh_history(rows, dict(process_noise=0, ci_weight=row['weight']))
                expected = np.array(row['corrected_mean'])
                expected[6] = revised_oracle.wrap(expected[6])
                np.testing.assert_allclose(result['mean'], expected, atol=1e-8, rtol=1e-8)
                np.testing.assert_allclose(result['covariance'], row['corrected_covariance'], atol=1e-8, rtol=1e-8)
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    for key in ('database', 'output', 'archive'):
        parser.add_argument('--' + key, type=Path, required=True)
    for key in ('database-sha256', 'reference', 'manifest', 'sequence'):
        parser.add_argument('--' + key, required=True)
    parser.add_argument('--witnesses', type=int, required=True)
    args = parser.parse_args()
    assert check_witnesses(args.archive) == args.witnesses > 0
    oracle = Path(revised_oracle.__file__)
    result, execution = verify_parallel(args.database, args.database_sha256, oracle, file_sha256(oracle),
        workers=4, progress=lambda row: print(json.dumps(row), flush=True))
    assert execution['rank_coverage_complete'] and execution['workers_used'] == 4
    assert result['sequence'] == args.sequence and result['events'] == 221
    binding = dict(kind='fresh_state', database_sha256=args.database_sha256, manifest_sha256=args.manifest,
                   entry_sha256=file_sha256(__file__), reference_sha256=args.reference,
                   revised_oracle_sha256=file_sha256(oracle), trigger_witnesses_verified=args.witnesses)
    args.output.mkdir()
    (args.output / 'result.json').write_text(json.dumps(dict(binding=binding, result=result,
        parallel_execution=execution, full_tracker_accepted=False), allow_nan=False))


if __name__ == '__main__':
    main()
