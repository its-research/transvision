"""Source-bound synthetic checks in the execution Python, no real sequence."""
import copy
import hashlib
import importlib.util
from pathlib import Path


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def rejected(fn):
    try: fn()
    except (AssertionError, ValueError, TypeError, KeyError): return
    raise AssertionError('invalid synthetic tree accepted')


def validate(numeric, candidate, binding, fixture_path, expected_fixture_SHA):
    assert hashlib.sha256(Path(fixture_path).read_bytes()).hexdigest() == expected_fixture_SHA
    fixture = module('pinned_synthetic_tree_fixture', fixture_path)
    original = numeric.RootTree
    reports = []
    for nodes in [1, 2, 128, 2000]:
        value = fixture.synthetic_snapshot(numeric, nodes)
        before = numeric.canonical(value)
        baseline = numeric.snapshot(value)
        with candidate.installed(numeric, binding) as observed:
            result = numeric.snapshot(value)
            assert fixture.tree_digest(result) == fixture.tree_digest(baseline)
            assert numeric.mass(value, result) == numeric.mass(value, baseline)
            assert result.cut(value['active'], value['frontier'], nodes) == baseline.cut(value['active'], value['frontier'], nodes)
        assert numeric.canonical(value) == before
        assert observed.calls == observed.completed == 1 and observed.rows == nodes + 1
        reports.append(dict(nodes=nodes, tree_fields_mass_cut_exact=True, proof=observed.stats()))
    good = fixture.synthetic_snapshot(numeric, 128)
    controls = [('zero_nodes', fixture.synthetic_snapshot(numeric, 0))]
    def add(name, mutate):
        value = copy.deepcopy(good); mutate(value); controls.append((name, value))
    add('root_digest', lambda v: v['prefixes'][0].__setitem__(7, '0'*64))
    add('parent', lambda v: v['prefixes'][-1].__setitem__(1, 0))
    add('depth', lambda v: v['prefixes'][-1].__setitem__(2, 2))
    add('jumps', lambda v: v['prefixes'][-1].__setitem__(6, '[]'))
    add('malformed_json', lambda v: v['prefixes'][-1].__setitem__(6, '[0,'))
    add('duplicate_cut', lambda v: v.__setitem__('active', [128, 128]))
    add('overlapping_frontier', lambda v: v.__setitem__('frontier', [127, 128]))
    for _, value in controls:
        rejected(lambda: numeric.snapshot(value))
        with candidate.installed(numeric, binding):
            rejected(lambda: numeric.snapshot(value))
    method = original._verify
    original._verify = lambda self: None
    try: rejected(lambda: candidate.installed(numeric, binding).__enter__())
    finally: original._verify = method
    atol = numeric.ATOL; numeric.ATOL = 1e-5
    try: rejected(lambda: candidate.installed(numeric, binding).__enter__())
    finally: numeric.ATOL = atol
    try:
        with candidate.installed(numeric, binding): raise RuntimeError('synthetic control')
    except RuntimeError: pass
    assert numeric.RootTree is numeric.tree_module.IndependentRootTree is original
    binding.verify_frozen_numeric(numeric)
    return dict(synthetic_candidate_checks_passed=True, positive=reports,
                malformed=[name for name, _ in controls],
                binding_controls=['altered_runtime_rejected', 'altered_tolerance_rejected', 'restored_after_error'],
                real_sequence_or_model_executed=False, original_ATOL_RTOL=[1e-8, 1e-8])
