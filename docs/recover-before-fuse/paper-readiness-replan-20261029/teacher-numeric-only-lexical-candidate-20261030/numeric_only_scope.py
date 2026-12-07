"""Scoped structural JSON decoding for the exact teacher3407 frozen oracle.

No target, state, witness, factor, numeric result or verified tree is cached.
The original oracle files remain unchanged and are checked before and after.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import time

CACHE_SHA = '93d1ccd7d68b08bd9e5e7abfd6ce4c85ff75863bc14653a68fe44b49b967a162'
JUMPS_SHA = 'ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956'
ORACLE_SHA = '686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'
TREE_SHA = '24be6bf660cbecadc3102320e18e5b12ff06063b050e4dfc44307d4defeea8a8'
VERIFY_METHOD_SHA = '63c0e5e9dfe899634d9076b2515ecb7587e55e497e6b3c43c1373f453df473f8'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observe_candidate(original, record, observe):
    """Return the exact original result; count only actual calls and successes."""
    def verified(*args, **kwargs):
        phase = record['current_phase']
        assert phase in ('numeric', 'trajectory')
        counts = record['label_counts'][phase]
        counts['started'] += 1
        result = original(*args, **kwargs)
        counts['completed'] += 1
        observe()
        return result
    return verified


@contextmanager
def installed(numeric, progress):
    folder = Path(__file__).resolve().parent
    jumps_path = folder / 'jumps_once.py'
    cache_path = folder / 'lexical_cache.py'
    assert sha(cache_path) == CACHE_SHA
    tree = numeric.tree_module
    oracle_path, tree_path = Path(numeric.__file__), Path(tree.__file__)
    assert sha(jumps_path) == JUMPS_SHA
    assert sha(oracle_path) == ORACLE_SHA and sha(tree_path) == TREE_SHA
    assert numeric.ATOL == numeric.RTOL == tree.ATOL == tree.RTOL == 1e-8
    assert tree.json is json
    original = numeric.RootTree
    assert original is tree.IndependentRootTree
    spec = importlib.util.spec_from_file_location('_bound_teacher_jumps_once', jumps_path)
    jumps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jumps)
    cache_spec = importlib.util.spec_from_file_location('_bound_lexical_decoder', cache_path)
    lexical = importlib.util.module_from_spec(cache_spec); cache_spec.loader.exec_module(lexical)
    decoder = lexical.Decoder()
    derived, proof = lexical.checked_method(original._verify, jumps, decoder)
    assert proof['original_method_source_sha256'] == VERIFY_METHOD_SHA
    assert proof['reverse_transform_full_AST_equals_original'] is True
    assert proof['original_assert_count'] == proof['candidate_assert_count'] == 12
    trajectory_derived, trajectory_proof = jumps.checked_method(original._verify)
    assert trajectory_proof['reverse_transform_full_AST_equals_original'] is True
    assert trajectory_proof['original_assert_count'] == trajectory_proof['candidate_assert_count'] == 12
    counts = dict(tree_verifications_started=0, tree_verifications_completed=0, prefix_rows=0)
    start_wall, start_cpu = time.monotonic(), time.process_time()
    last_observed = start_wall

    def observe(final=False):
        nonlocal last_observed
        current = time.monotonic()
        if final or current - last_observed >= 15:
            progress(dict(stage='independent_teacher_lexical_decode_cache', **counts,
                          current_phase=record['current_phase'],
                          label_counts={k:dict(v) for k,v in record['label_counts'].items()},
                          wall_seconds=current-start_wall,
                          CPU_seconds=time.process_time()-start_cpu,
                          final=final, lexical_cache_stats=decoder.stats(), numeric_results_cached=False,
                          tree_validation_cached=False))
            last_observed = current

    class ParsedOnceTree(original):
        def _verify(self):
            counts['tree_verifications_started'] += 1
            counts['prefix_rows'] += len(self.p)
            phase = record['current_phase']
            assert phase in ('numeric', 'trajectory'), 'Unknown oracle phase'
            if phase == 'numeric':
                derived(self)
            else:
                trajectory_derived(self)
            counts['tree_verifications_completed'] += 1
            observe()

    for key in ('__init__', 'ancestor', 'cut', 'upper'):
        assert getattr(ParsedOnceTree, key) is getattr(original, key)
    record = dict(kind='teacher3407_numeric_only_lexical_cache_structure_v1', jumps_sha256=JUMPS_SHA,
                  helper_sha256=sha(__file__), lexical_decoder_sha256=CACHE_SHA, frozen_oracle_sha256=ORACLE_SHA,
                  frozen_tree_sha256=TREE_SHA, transformation=proof, counts=counts,
                  numeric_results_cached=False, tree_validation_cached=False,
                  lexical_cache_phases=['numeric'], trajectory_transformation=trajectory_proof,
                  independent_numeric_recomputation_preserved=True,
                  semantic_ATOL_RTOL=[1e-8, 1e-8], current_phase='not_started',
                  label_counts={phase:dict(started=0,completed=0) for phase in ('numeric','trajectory')})
    original_candidate = numeric.verify_candidate
    observed_candidate = observe_candidate(original_candidate, record, observe)
    numeric.RootTree = tree.IndependentRootTree = ParsedOnceTree
    numeric.verify_candidate = observed_candidate
    try:
        yield record
    finally:
        unchanged = (numeric.RootTree is ParsedOnceTree and tree.IndependentRootTree is ParsedOnceTree
                     and numeric.verify_candidate is observed_candidate)
        numeric.RootTree = tree.IndependentRootTree = original
        numeric.verify_candidate = original_candidate
        record['lexical_cache_stats'] = decoder.stats()
        assert unchanged, 'Scoped teacher tree binding changed during verification'
        assert sha(cache_path) == CACHE_SHA
        assert sha(jumps_path) == JUMPS_SHA
        assert sha(oracle_path) == ORACLE_SHA and sha(tree_path) == TREE_SHA
        record['wall_seconds'] = time.monotonic()-start_wall
        record['CPU_seconds'] = time.process_time()-start_cpu
        observe(final=True)
