"""Recompute every state in an unchanged historical archive with the adopted CI oracle."""
import argparse
import json
from pathlib import Path

import revised_oracle
from parallel_fresh_state import file_sha256, verify_parallel


def main():
    parser = argparse.ArgumentParser()
    for name in ('database', 'output', 'readback'):
        parser.add_argument('--'+name, type=Path, required=True)
    for name in ('database-sha256', 'reference', 'manifest', 'sequence', 'review'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    readback = json.loads(args.readback.read_bytes())
    db_sha = args.database_sha256
    assert args.database.is_absolute() and readback['database']['sha256'] == db_sha
    assert readback['prior_ci_review_sha256'] == args.review
    assert readback['all_event_ids_and_serialized_outputs_verified'] is True
    oracle = Path(revised_oracle.__file__)
    result, execution = verify_parallel(args.database, db_sha, oracle, file_sha256(oracle),
        workers=4, progress=lambda record: print(json.dumps(record), flush=True))
    assert result['sequence'] == args.sequence and result['events'] == readback['events']
    assert result['stored_states_and_chosen_outputs_checked'] is True
    assert execution['workers_used'] == 4 and execution['rank_coverage_complete']
    assert execution['per_process_blas_threads_verified'] and len({s['pid'] for s in execution['shards']}) == 4
    assert result['atol'] == result['rtol'] == 1e-8
    binding = dict(kind='fresh_state', unit=readback['unit'], database=str(args.database), database_sha256=db_sha,
                   entry_sha256=file_sha256(__file__), reference_sha256=args.reference, manifest_sha256=args.manifest,
                   revised_oracle_sha256=file_sha256(oracle), prior_ci_review_sha256=args.review,
                   readback_sha256=file_sha256(args.readback), automatic_retry=False)
    args.output.mkdir()
    (args.output/'result.json').write_text(json.dumps(dict(binding=binding, result=result,
        parallel_execution=execution), allow_nan=False))


if __name__ == '__main__':
    main()
