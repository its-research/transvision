"""UNTESTED source-preserving metadata mapping; not teacher admission.

Prepare on Mac as text only. Execution, SHA work and controls belong on Linux
after specific staging/check authorization. No model or numeric oracle is used.
The caller must still execute the original scientific/provenance gates.
"""
import hashlib
import json
from pathlib import Path
import sys

STAGES = ('structure', 'causal', 'fresh_state',
          'conditional_action_search', 'runtime_raw_cache203_context')
OLD_MODE = 'five_frozen'
NEW_MODE = 'four_frozen_plus_independently_paired_optimized_fresh'
MODEL = '026e46047d8c92d2fccbbcc9017ba362f7047cbe40b88ec85b91a9ac15d113b6'
PLAN = '470f3b3c8aad30fd5363ceb87259b8d7c92e739d62aeb2c13bd79545af282f33'


def require(value, message):
    if not value:
        raise ValueError(message)


def load_pinned(path, expected_sha):
    require(sys.platform == 'linux' and not sys.flags.optimize, 'Linux only')
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'ordinary source required')
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    fields = ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
    require(all(getattr(before, k) == getattr(after, k) for k in fields),
            'source changed during metadata read')
    require(hashlib.sha256(raw).hexdigest() == expected_sha, 'source SHA mismatch')
    return json.loads(raw)


def map_parts(rank_specs, expected_sequences):
    """Expose unchanged semantic dictionaries with explicit execution lineage.

    expected_sequences must come from independently pinned original byte
    admission, never be inferred from the reports being checked.
    """
    require(sys.platform == 'linux' and not sys.flags.optimize, 'Linux only')
    require(len(rank_specs) == 8, 'eight rank sources required')
    require(len(expected_sequences) == 46, 'original 46-sequence admission required')
    expected = {s['sequence_id']: s for s in expected_sequences}
    require(len(expected) == 46, 'duplicate original sequence')
    require(sum(s['events'] for s in expected.values()) == 7445, 'original events differ')
    ranks, seen, parts, provenance = set(), set(), [], []
    for spec in rank_specs:
        rank = spec['rank']
        require(type(rank) is int and rank in range(8) and rank not in ranks,
                'duplicate or invalid rank')
        ranks.add(rank)
        report = load_pinned(spec['path'], spec['sha256'])['verification']
        require(report['rank'] == rank and report['world_size'] == 8, 'rank identity differs')
        require(report['plan_sha256'] == PLAN and report['final_model_sha256'] == MODEL,
                'plan or final model differs')
        mode = OLD_MODE if rank == 0 else NEW_MODE
        if rank != 0:
            require(report['semantic_mode'] == mode, 'optimized execution lineage lost')
        require(report['bytes_events_factors_accepted'] is True, 'input/factor source not admitted')
        require(report['full_forest_accepted'] is False and
                report['paper_performance_complete'] is False, 'scope promotion')
        for row in report['sequences']:
            sid = row['sequence_id']
            require(sid in expected and sid not in seen, 'unexpected or duplicate sequence')
            seen.add(sid)
            original = expected[sid]
            for key in ('events', 'nodes', 'database_sha256'):
                require(row[key] == original[key], 'byte-admission mismatch: ' + key)
            checks = row['semantic_checks']
            require(checks['sequence_id'] == sid and
                    checks['database_sha256'] == row['database_sha256'], 'semantic source differs')
            require(all(k in checks for k in STAGES), 'missing original semantic stage')
            if rank == 0:
                require(checks['all_five_frozen_oracles_returned'] is True, 'old original scope missing')
            else:
                require(checks['semantic_mode'] == mode and
                        checks['all_five_original_semantic_standards_checked'] is True,
                        'paired semantic scope missing')
                require(checks['all_five_frozen_oracles_returned'] is False,
                        'optimized fresh relabelled as original body')
                fresh = checks['fresh_state']
                require('paired_fresh_state_equivalence' in fresh and
                        'independent_pair_provenance' in fresh, 'paired witness missing')
                pair, lineage = (fresh['paired_fresh_state_equivalence'],
                                 fresh['independent_pair_provenance'])
                require(pair['mode'] == mode and
                        pair['frozen_verify_database_body_executed'] is False and
                        pair['frozen_fresh_history_pairing_executed'] is True and
                        pair['clean_child_exit'] is True, 'paired execution identity differs')
                for key in ('qualification_sha256', 'wrapper_sha256'):
                    require(pair[key] == lineage[key], 'paired provenance differs: ' + key)
                require(pair['wrapper_sha256'] == report['paired_fresh_wrapper_sha256'],
                        'rank wrapper binding differs')
            # Preserve original numeric dictionaries; do not fabricate missing
            # fields, flags, error bounds, counts, or execution identities.
            parts.append({k: checks[k] for k in ('sequence_id', 'database_sha256', *STAGES)})
            provenance.append(dict(sequence_id=sid, rank=rank, source_path=str(spec['path']),
                                   report_sha256=spec['sha256'], semantic_mode=mode))
    require(ranks == set(range(8)) and seen == set(expected), 'incomplete cohort')
    require(sum(p['rank'] == 0 for p in provenance) == 6, 'original reuse coverage differs')
    return dict(parts=sorted(parts, key=lambda p: p['sequence_id']),
                provenance=sorted(provenance, key=lambda p: p['sequence_id']),
                mapping_only=True, original_cohort_gate_executed=False,
                teacher_prerequisite_qualified=False, teacher_task_created=False,
                paper_performance_complete=False)
