"""Linux synthetic structure controls, preceding any original sequence replay."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import sys

PINS = {'teacher_jumps_scope.py': '8d60af6f26d864777f7c7b0841200f249ec3e05ace7f3afbc4b7438c4ad731c3', 'jumps_once.py': 'ea4c0b597f5ce49b36c9d331f12338f8049236acdb6f621f0e85f85fd41a8956', 'synthetic_snapshot_fixture.py': 'f2a9748172de9f174bd25b373d0016ad05f987a9d2a435c305455aa8435f0b53'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec); spec.loader.exec_module(result)
    return result


def rejected(operation):
    try:
        operation()
    except (AssertionError, ValueError, TypeError, KeyError):
        return
    raise AssertionError('Malformed synthetic tree was accepted')


def validate(runtime, output, require_linux=True):
    assert (sys.platform == 'linux' or not require_linux) and not sys.flags.optimize
    here = Path(__file__).resolve().parent
    for name, digest in PINS.items():
        assert sha(here / name) == digest
    sys.path.insert(0, str(runtime))
    trajectory = load('qualification_synthetic_trajectory', runtime / 'independent-storage-v2/trajectory.py')
    numeric = trajectory.numeric
    fixture = load('qualification_pinned_fixture', here / 'synthetic_snapshot_fixture.py')
    scope = load('qualification_real_teacher_scope', here / 'teacher_jumps_scope.py')
    original = numeric.RootTree; candidate_fn = numeric.verify_candidate
    rows = []
    for count in (1, 2, 128, 2000):
        value = fixture.synthetic_snapshot(numeric, count)
        before = numeric.canonical(value); baseline = numeric.snapshot(value)
        with scope.installed(numeric, lambda _: None) as proof:
            candidate = numeric.snapshot(value)
        assert fixture.tree_digest(candidate) == fixture.tree_digest(baseline)
        assert numeric.mass(value, candidate) == numeric.mass(value, baseline)
        assert candidate.cut(value['active'], value['frontier'], count) == baseline.cut(value['active'], value['frontier'], count)
        assert before == numeric.canonical(value)
        assert proof['counts'] == dict(tree_verifications_started=1, tree_verifications_completed=1, prefix_rows=count+1)
        assert numeric.RootTree is numeric.tree_module.IndependentRootTree is original and numeric.verify_candidate is candidate_fn
        rows.append(dict(nodes=count, original_and_candidate_tree_mass_cut_exact=True))
    good = fixture.synthetic_snapshot(numeric, 128)
    cases = []
    def add(name, change):
        value = copy.deepcopy(good); change(value); cases.append((name, value))
    add('root_digest', lambda v: v['prefixes'][0].__setitem__(7, '0'*64))
    add('parent', lambda v: v['prefixes'][-1].__setitem__(1, 0))
    add('depth', lambda v: v['prefixes'][-1].__setitem__(2, 2))
    add('jumps', lambda v: v['prefixes'][-1].__setitem__(6, '[]'))
    add('malformed_json', lambda v: v['prefixes'][-1].__setitem__(6, '[0,'))
    add('duplicate_cut', lambda v: v.__setitem__('active', [128, 128]))
    add('overlapping_frontier', lambda v: v.__setitem__('frontier', [127, 128]))
    for _, value in cases:
        rejected(lambda: numeric.snapshot(value))
        with scope.installed(numeric, lambda _: None):
            rejected(lambda: numeric.snapshot(value))
        assert numeric.RootTree is original and numeric.verify_candidate is candidate_fn
    method = original._verify; original._verify = lambda self: None
    try:
        rejected(lambda: scope.installed(numeric, lambda _: None).__enter__())
    finally:
        original._verify = method
    atol = numeric.ATOL; numeric.ATOL = 1e-5
    try:
        rejected(lambda: scope.installed(numeric, lambda _: None).__enter__())
    finally:
        numeric.ATOL = atol
    try:
        with scope.installed(numeric, lambda _: None):
            raise RuntimeError('restoration control')
    except RuntimeError:
        pass
    assert numeric.RootTree is numeric.tree_module.IndependentRootTree is original and numeric.verify_candidate is candidate_fn
    report = dict(kind='teacher3407_linux_synthetic_source_bound_controls_v1', passed=True,
                  positive=rows, malformed_rejected_by_both=[name for name, _ in cases],
                  altered_source_and_tolerance_rejected=True, restored_after_error=True,
                  original_ATOL_RTOL=[1e-8, 1e-8], real_sequence_or_model_executed=False,
                  pinned_sources=PINS, Linux_execution=sys.platform == 'linux',
                  Linux_admission_qualified=False)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--runtime', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True); a = ap.parse_args()
    validate(a.runtime, a.output)


if __name__ == '__main__':
    main()
