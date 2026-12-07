"""Software-only controls: no original pose loops, geometry, model, or metrics."""
from pathlib import Path
import ast
import copy
import datetime
import hashlib
import json
import tempfile
import fixture_adapter as c


def main():
    checks = []

    def reject(name, fn):
        try:
            fn()
        except (ValueError, FileNotFoundError):
            checks.append({'name': name, 'rejected': True})
        else:
            raise AssertionError(name)

    contract_path = c.P / 'candidate-contract.json'
    c.descriptor(json.loads(contract_path.read_bytes()))
    checks.append({'name': 'exact_fixture_contract', 'passed': True})
    for key, value in [('fixture_only', False), ('frames', 783),
                       ('metric_execution_authorized', True),
                       ('real_prediction_cohort_admission_granted', True),
                       ('fixture_only', 1), ('frames', True),
                       ('original_wrapper_sha256', '0' * 64)]:
        candidate = copy.deepcopy(c.CONTRACT)
        candidate[key] = value
        reject('descriptor_' + key + '_' + str(value), lambda: c.descriptor(candidate))
    candidate = dict(c.CONTRACT, unknown=True)
    reject('descriptor_unknown_field', lambda: c.descriptor(candidate))
    source = c.WRAPPER.read_text()
    assert c.sha(c.WRAPPER) == c.CONTRACT['original_wrapper_sha256']
    assert c.sha(c.ATTESTOR) == c.CONTRACT['attestor_sha256']
    assert c.sha(c.PINS) == c.CONTRACT['attestation_pins_sha256']
    original = c.load_module(c.WRAPPER, '_preparation_only_frozen_converter')

    def never_called(row):
        raise AssertionError('software control must not execute numeric conversion')

    derived, proof = c.derive_convert(source, vars(original), never_called)
    assert callable(derived) and proof['reverse_AST_matches_entire_original_convert']
    checks.append({'name': 'whole_conversion_AST_reverse_identity', 'passed': True})
    # Neither a missing guard nor two guards can silently create a derivative.
    reject('missing_guard', lambda: c.derive_convert(
        source.replace("rigid_transform(pose['world_to_ego'])", 'None'), vars(original), never_called))
    reject('duplicate_guard', lambda: c.derive_convert(
        source.replace("rigid_transform(pose['world_to_ego'])",
                       "rigid_transform(pose['world_to_ego']); rigid_transform(pose['world_to_ego'])"),
        vars(original), never_called))
    tree = ast.parse(source)
    assert sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == 'rigid_transform' for n in ast.walk(
                   next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'convert'))) == 1
    with tempfile.TemporaryDirectory(prefix='rbf-fixture-preparation-') as td:
        base = Path(td)
        m = base / 'manifest.json'
        for value in (False, 1, None):
            m.write_text(json.dumps({'fixture': value}))
            reject('real_or_nonbool_fixture_' + str(value), lambda: c.fixture_manifest(m, c.sha(m)))
        m.write_text(json.dumps({'fixture': True}))
        assert c.fixture_manifest(m, c.sha(m))['fixture'] is True
        reject('manifest_sha_tamper', lambda: c.fixture_manifest(m, '0' * 64))
        reject('missing_specific_once_grant', lambda: c.run_once(
            grant_path=base / 'absent-grant.json', grant_sha256='0' * 64,
            manifest=m, manifest_sha256=c.sha(m), source=base, output=base / 'out'))
        assert not (base / 'out').exists() and not (base / 'out.once-claim.json').exists()
    paths = [Path(__file__), c.P / 'fixture_adapter.py', contract_path, c.WRAPPER, c.ATTESTOR, c.PINS]
    result = {'kind': 'v2v_source_matrix_fixture_preparation_controls_v1',
              'at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
              'checks': checks, 'AST_proof': proof,
              'original_numeric_pose_or_geometry_calls': 0, 'model_or_metric_calls': 0,
              'real_prediction_cohort_accepted': False, 'scientific_acceptance': False,
              'remaining': ['independent full fixture output reader and source-bound control orchestration',
                            'specific once-only geometry-control authorization',
                            'original generic rigid-gate failures remain unresolved for real metric admission',
                            'complete independently qualified real prediction cohort'],
              'sources': [{'path': str(p), 'bytes': p.stat().st_size,
                           'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]}
    path = c.P / ('preparation-controls-' + datetime.datetime.now().strftime('%Y%m%dT%H%M%S') + '.json')
    with path.open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'path': str(path), 'checks': len(checks), 'scientific_acceptance': False}))


if __name__ == '__main__':
    main()
