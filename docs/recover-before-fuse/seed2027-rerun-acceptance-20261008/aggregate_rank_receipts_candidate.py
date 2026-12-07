"""Verify full cohort rank-receipt coverage, not fresh forest state semantics.

Caller must independently bind the supplied original plan, groups, row counts,
registered artifact identities and verifier source. No implicit task admission.
"""
import hashlib
import json
import math
from pathlib import Path


def aggregate(paths, *, plan, groups, rows_by_sequence, registered_artifacts,
              verifier_sha256, extractor_sha256):
    world = plan['world_size']
    assert len(paths) == world == 8
    assert len(groups) == 46 and set(groups) == set(rows_by_sequence)
    assert sum(len(v) for v in groups.values()) == 7445
    recipe_sha = hashlib.sha256(json.dumps(plan, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    ranks, sequences, bindings = set(), set(), []
    for supplied in paths:
        path = Path(supplied)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        released = json.loads(path.with_name(path.name + '.released.json').read_bytes())
        assert released['release_status'] == 'completed'
        assert released['verification_receipt_sha256'] == digest
        assert released['original_cloud_artifact_deleted'] is False
        storage, check = report['storage'], report['verification']
        rank = check['rank']
        assert type(rank) is int and 0 <= rank < world and rank not in ranks
        ranks.add(rank)
        registered = registered_artifacts['replay-rank' + str(rank)]
        assert storage['archive_sha256'] == check['archive_sha256'] == released['archive_sha256'] == registered['sha256']
        assert storage['archive_bytes'] == registered['bytes']
        assert storage['stored_member_byte_readback'] is True
        assert storage['extractor_sha256'] == extractor_sha256
        assert released['released_bytes'] == sum(f['bytes'] for f in storage['files'])
        assert check['verifier_sha256'] == verifier_sha256 and check['world_size'] == world
        assert check['plan_sha256'] == recipe_sha
        assert check['final_model_sha256'] == plan['final_refit_model_sha256']
        assert check['bytes_events_factors_accepted'] is True
        results = check['sequences']
        wanted = sorted(groups)[rank::world]
        assert len(results) == len(wanted) and sorted(s['sequence_id'] for s in results) == wanted
        for result in results:
            sequence = result['sequence_id']
            assert sequence not in sequences
            sequences.add(sequence)
            assert result['events'] == len(groups[sequence])
            assert result['nodes'] == rows_by_sequence[sequence]
            error = result['max_factor_difference_to_admitted_final_refit_forward']
            assert math.isfinite(error) and error >= 0
            database_sha = result['database_sha256']
            assert len(database_sha) == 64 and all(c in '0123456789abcdef' for c in database_sha)
        bindings.append({'rank': rank, 'path': str(path), 'sha256': digest})
    assert ranks == set(range(world)) and sequences == set(groups)
    return {'rank_receipt_coverage_verified': True, 'ranks': world, 'sequences': len(sequences),
            'events': 7445, 'reference_rows': sum(rows_by_sequence.values()),
            'plan_sha256': recipe_sha, 'receipt_bindings': bindings,
            'scope': 'candidate receipt coverage only; upstream qualification and fresh semantics remain required',
            'full_forest_accepted': False, 'paper_performance_complete': False}
