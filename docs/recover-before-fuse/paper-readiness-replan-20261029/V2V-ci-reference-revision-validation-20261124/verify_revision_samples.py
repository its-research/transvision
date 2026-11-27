"""Verify the isolated CI revision against registered witnesses on Linux.

This produces sample evidence for the revision review. Full-unit and all-81
acceptance require the subsequent checks described in validation-spec.md.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import types


ROOT = Path(__file__).resolve().parent
PLAN_SHA = '49cc0fbb56649c3be797a59e07fcfa0af4a172329940aa1a64fd5d5599849ce5'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)


def validate_package(plan, runtime):
    assert len(plan['units']) == 81
    assert [row['unit'] for row in plan['units']] == list(range(81))
    assert len({(r['seed'], r['sequence_id'], r['delay_us']) for r in plan['units']}) == 81
    assert sum(r['events'] for r in plan['units']) == plan['total_events'] == 17937
    assert sum(r['expected_original_factor_rows'] for r in plan['units']) == plan['total_factor_rows'] == 2084455
    for name, pin in plan['candidate_sources'].items():
        path = ROOT / name
        assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
        compile(path.read_text(), str(path), 'exec')
    for name, pin in plan['frozen_sources'].items():
        path = runtime / name
        assert path.stat().st_size == pin['bytes'] and sha(path) == pin['sha256']
    assert sha(ROOT / 'runtime_readonly.py') == 'ae6c868b916acdee0c64ce2a41bbc8323bad1214cff182c267790914f4c3492a'


def load_frozen_fusion(runtime):
    # Only the two hash-checked source modules are imported into isolated packages.
    package = '_v2v_ci_validation'
    module = types.ModuleType(package)
    module.__path__ = [str(runtime / 'transvision/models/event_track_v2x')]
    sys.modules[package] = module
    for name in ('arrays', 'fusion'):
        path = runtime / 'transvision/models/event_track_v2x' / (name + '.py')
        spec = importlib.util.spec_from_file_location(package + '.' + name, path)
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = loaded
        spec.loader.exec_module(loaded)
    return loaded.covariance_intersection


def run(plan, runtime, witness):
    assert sys.platform.startswith('linux'), 'Numerical validation runs on the admitted Linux worker'
    import numpy as np
    import scipy
    assert np.__version__ == '1.26.4' and scipy.__version__ == '1.14.1'
    from runtime_readonly import inspect_numpy_blas
    blas = inspect_numpy_blas(np)
    assert all(item['threads'] == 1 for row in blas for item in row['interfaces'])
    assert sha(witness) == plan['witness_bundle']['sha256']
    original = load_frozen_fusion(runtime)
    candidate = {'np': np}
    independent = {'np': np}
    load_functions(ROOT / 'positive_candidate.py', ('log_ci',), candidate)
    load_functions(ROOT / 'ci-control.py', ('fit', 'controls'), independent)
    reports = {}
    with tarfile.open(witness) as archive:
        manifest = json.load(archive.extractfile('manifest.json'))
        records = {}
        for ref in manifest['registered_readbacks']:
            body = archive.extractfile(ref['path']).read()
            assert len(body) == ref['bytes'] and hashlib.sha256(body).hexdigest() == ref['sha256']
            records[ref['key']] = body
        log = [json.loads(line) for line in records['unit34-event47-fusion-log'].splitlines()]
        inputs34, = [row['state_guard_fusion_inputs'] for row in log if 'state_guard_fusion_inputs' in row]
        inputs = {34: inputs34, 43: json.loads(records['unit43-frozen-first-invalid-CI.json'])}
        claims = {34: json.loads(records['unit34-log-dimensions-sample']),
                  43: json.loads(records['unit43-frozen-sample'])}
        for unit, record in inputs.items():
            x = np.array(record['left_mean'], dtype=float)
            y = np.array(record['right_mean'], dtype=float)
            A = np.array(record['left_covariance'], dtype=float)
            B = np.array(record['right_covariance'], dtype=float)
            y[6] = x[6] + (y[6] - x[6] + np.pi) % (2 * np.pi) - np.pi
            weight = record['weight']
            assert weight == plan['original_fixed_weight']
            assert (x[3:6] > 0).all() and (y[3:6] > 0).all()
            baseline = original(x, A, y, B, weight_first=weight)
            np.testing.assert_allclose(baseline.mean, record['result_mean'], atol=1e-8, rtol=1e-8)
            assert baseline.mean[3] < 0
            mean, covariance = candidate['log_ci'](x, A, y, B, weight)
            oracle_mean, oracle_covariance = independent['fit'](x, A, y, B, weight)
            np.testing.assert_allclose(mean, oracle_mean, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(covariance, oracle_covariance, atol=1e-8, rtol=1e-8)
            controls = independent['controls'](record, claims[unit])
            reports[str(unit)] = dict(frozen_length=float(baseline.mean[3]),
                                     candidate_dimensions=mean[3:6].tolist(),
                                     all_nine_means_and_full_covariance_match_QR=True,
                                     independent_controls=controls)
    return dict(scope='isolated event 000047 witnesses', reports=reports,
                frozen_acceptance_redefined=False, full_unit_acceptance=False,
                all81_consistency_proven=False, plan_sha256=sha(ROOT / 'validation-plan.json'),
                witness_sha256=sha(witness), numpy=np.__version__, scipy=scipy.__version__, blas=blas,
                inventory_impact=dict(units=len(plan['units']), total_events=plan['total_events'],
                                      factor_rows=plan['total_factor_rows'],
                                      same_sequence_units=plan['same_sequence_units'],
                                      source_binding_complete=plan['all81_source_binding_complete'],
                                      path_consistency_pending_units=list(range(81))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--witness', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-package', action='store_true')
    args = parser.parse_args()
    assert sha(ROOT / 'validation-plan.json') == PLAN_SHA
    plan = json.loads((ROOT / 'validation-plan.json').read_text())
    validate_package(plan, args.runtime_root)
    if args.check_package:
        print(json.dumps(dict(package_valid=True, units=81, numerical_validation_executed=False)))
        return
    assert args.witness is not None and args.output is not None
    report = run(plan, args.runtime_root, args.witness)
    with args.output.open('x') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
