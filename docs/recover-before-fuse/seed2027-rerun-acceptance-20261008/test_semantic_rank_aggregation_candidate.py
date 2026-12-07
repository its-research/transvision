"""Synthetic full-shape receipt controls, never experimental acceptance."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from aggregate_semantic_rank_receipts_candidate import aggregate_semantics
from semantic_sequence_adapter_candidate import ORDER


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def run(mode):
    groups = {f'{i:04d}': [{}] * (162 if i < 39 else 161) for i in range(46)}
    assert sum(map(len, groups.values())) == 7445
    plan = dict(world_size=8, final_refit_model_sha256='m')
    registered, paths = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for rank in range(8):
            rows = []
            for sid in sorted(groups)[rank::8]:
                row = dict(sequence_id=sid, events=len(groups[sid]), nodes=1,
                           database_sha256='a'*64,
                           max_factor_difference_to_admitted_final_refit_forward=0.0)
                semantic = dict(sequence_id=sid, database_sha256=row['database_sha256'],
                                all_five_frozen_oracles_returned=True)
                for name in ORDER:
                    semantic[name] = dict(events=row['events'], sequence_id=sid)
                semantic['causal']['observations'] = 1
                semantic['runtime_raw_cache203_context'].update(rows=1,
                    complete_original_sequence=True,
                    all_203_features_and_world_state_values_bound_to_raw_cache=True,
                    all_contexts_bound_to_exact_first_arrival_history=True)
                rows.append(dict(row, semantic_checks=semantic))
            check = dict(rank=rank, world_size=8, archive_sha256=str(rank)*64,
                         verifier_sha256='v', factor_verifier_sha256='v',
                         semantic_rank_verifier_sha256='s', semantic_sequence_adapter_sha256='a',
                         plan_sha256=digest(plan), final_model_sha256='m',
                         bytes_events_factors_accepted=True,
                         all_rank_sequences_five_oracles_returned=True, sequences=rows,
                         factor_rows_sha256=digest([{k:v for k,v in r.items() if k!='semantic_checks'} for r in rows]))
            if rank == 0:
                semantic = rows[0]['semantic_checks']
                if mode == 'missing_oracle': del semantic['fresh_state']
                if mode == 'wrong_events': semantic['structure']['events'] -= 1
                if mode == 'wrong_database': semantic['database_sha256'] = 'b'*64
                if mode == 'wrong_source': check['semantic_rank_verifier_sha256'] = 'other'
                if mode == 'false_context': semantic['runtime_raw_cache203_context']['all_contexts_bound_to_exact_first_arrival_history'] = False
                if mode == 'wrong_factor_rows': check['factor_rows_sha256'] = 'c'*64
                if mode == 'wrong_model': check['final_model_sha256'] = 'other'
            storage = dict(archive_sha256=check['archive_sha256'], archive_bytes=10,
                           stored_member_byte_readback=True, extractor_sha256='e', files=[{'bytes':20}])
            registered['replay-rank'+str(rank)] = dict(sha256=storage['archive_sha256'], bytes=10)
            path = Path(tmp)/f'{rank}.json';path.write_text(json.dumps(dict(storage=storage,verification=check)))
            released = dict(release_status='completed', original_cloud_artifact_deleted=False,
                            verification_receipt_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            archive_sha256=storage['archive_sha256'], released_bytes=20)
            path.with_name(path.name+'.released.json').write_text(json.dumps(released));paths.append(path)
        try:
            result = aggregate_semantics(paths, semantic_rank_sha256='s', semantic_adapter_sha256='a',
                plan=plan, groups=groups, rows_by_sequence={s:1 for s in groups},
                registered_artifacts=registered, verifier_sha256='v', extractor_sha256='e')
        except (AssertionError, KeyError):
            assert mode != 'success';return dict(case=mode,rejected=True)
        assert mode == 'success' and result['all_sequence_semantic_receipt_coverage_verified']
        assert not result['full_forest_accepted']
        return dict(case=mode,coverage_verified=True,full_forest_accepted=False)

if __name__ == '__main__':
    print(json.dumps(dict(controls=[run(mode) for mode in ('success','missing_oracle','wrong_events',
        'wrong_database','wrong_source','false_context','wrong_factor_rows','wrong_model')],
        synthetic=True, scientific_acceptance=False)))
