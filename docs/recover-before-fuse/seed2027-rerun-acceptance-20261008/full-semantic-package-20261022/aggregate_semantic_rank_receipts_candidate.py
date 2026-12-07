"""Full rank semantic receipt coverage; input/oracle qualification is external.

This cannot upgrade synthetic or unqualified oracle output to forest acceptance.
"""
import hashlib
import json
from pathlib import Path

from aggregate_rank_receipts_candidate import aggregate
from semantic_sequence_adapter_candidate import ORDER


def aggregate_semantics(paths, *, semantic_rank_sha256, semantic_adapter_sha256,
                        **factor_contract):
    paths = [Path(p) for p in paths]
    files = paths + [p.with_name(p.name + '.released.json') for p in paths]
    before = {p: p.read_bytes() for p in files}
    result = aggregate(paths, **factor_contract)
    for path in paths:
        check = json.loads(before[path])['verification']
        assert check['semantic_rank_verifier_sha256'] == semantic_rank_sha256
        assert check['semantic_sequence_adapter_sha256'] == semantic_adapter_sha256
        assert check['factor_verifier_sha256'] == factor_contract['verifier_sha256']
        assert check['all_rank_sequences_five_oracles_returned'] is True
        factor_rows = []
        for row in check['sequences']:
            semantic = row['semantic_checks']
            assert semantic['sequence_id'] == row['sequence_id']
            assert semantic['database_sha256'] == row['database_sha256']
            assert semantic['all_five_frozen_oracles_returned'] is True
            for name in ORDER:
                oracle = semantic[name]
                assert oracle['events'] == row['events']
                if 'sequence_id' in oracle:
                    assert oracle['sequence_id'] == row['sequence_id']
            raw = semantic['runtime_raw_cache203_context']
            assert raw['rows'] == row['nodes']
            for key in ('complete_original_sequence',
                        'all_203_features_and_world_state_values_bound_to_raw_cache',
                        'all_contexts_bound_to_exact_first_arrival_history'):
                assert raw[key] is True
            assert semantic['causal']['observations'] == row['nodes']
            factor_rows.append({k: v for k, v in row.items() if k != 'semantic_checks'})
        digest = hashlib.sha256(json.dumps(factor_rows, sort_keys=True,
            separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        assert digest == check['factor_rows_sha256']
    assert all(p.read_bytes() == raw for p, raw in before.items()), 'receipts changed during aggregation'
    result.update(all_sequence_semantic_receipt_coverage_verified=True,
                  semantic_rank_verifier_sha256=semantic_rank_sha256,
                  semantic_sequence_adapter_sha256=semantic_adapter_sha256,
                  scope='Eight-rank byte/factor and five-oracle receipt coverage only; '
                        'independent frozen input and oracle qualification still required',
                  full_forest_accepted=False, paper_performance_complete=False)
    return result
