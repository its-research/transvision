"""Unexecuted fixture conversion candidate; not a native-metric admission.

Only the pose admission expression differs from the source-pinned converter.
The original generic rigid predicate, geometry, and default CLI remain intact.
Real predictions and metric execution are deliberately outside this candidate.
"""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json

P = Path(__file__).resolve().parent
ROOT = P.parents[3]
WRAPPER = ROOT / 'tools/event_track_v2x/evaluate_v2v4real_native_vehicle.py'
ATTESTOR = ROOT / 'docs/recover-before-fuse/V2V-original-pose-attestation-candidate-20261027/original_pose_attestation.py'
PINS = ATTESTOR.with_name('source-pins.json')
CONTRACT = {
    'kind': 'v2v4real_frozen_original_matrix_fixture_conversion_contract_v1',
    'fixture_only': True,
    'original_wrapper_sha256': '062a896f1597c3257eafb321bcb625df2144690b52cdd92febf08252269ea7da',
    'attestor_sha256': 'e448da579d51af8800358f2c065ad6ca17f5b1607951236c575eafd98367136c',
    'attestation_pins_sha256': '32ff622ab1f40b2a036f2a3036d5f2f399acd22e1723ad0c18e1f5addadb7978',
    'attestation_contract': 'v2v4real_literal_original_matrix_inverse_attestation_candidate_v1',
    'frames': 1993,
    'generic_rigid_predicate_unchanged': True,
    'matrices_and_original_tolerances_unchanged': True,
    'GT_extra_world_roundtrip_forbidden': True,
    'metric_execution_authorized': False,
    'real_prediction_cohort_admission_granted': False,
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def descriptor(value):
    # Equality alone would admit integer 1 for True and False for zero.
    if (set(value) != set(CONTRACT) or value != CONTRACT
            or any(type(value[k]) is not type(v) for k, v in CONTRACT.items())):
        raise ValueError('exact fixture-only contract required')
    return value


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def derive_convert(source, namespace, attest_record):
    tree = ast.parse(source)
    original = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'convert')
    candidate = copy.deepcopy(original)
    before = ast.parse("rigid_transform(pose['world_to_ego'])", mode='eval').body
    after = ast.parse('_attest_pose_contract_record(pose)', mode='eval').body

    class Replace(ast.NodeTransformer):
        def __init__(self, old, new):
            self.old, self.new, self.count = old, new, 0

        def visit_Call(self, node):
            if ast.dump(node) == ast.dump(self.old):
                self.count += 1
                return ast.copy_location(copy.deepcopy(self.new), node)
            return self.generic_visit(node)

    change = Replace(before, after)
    candidate = change.visit(candidate)
    if change.count != 1:
        raise ValueError('expected exactly one original pose guard')
    reverse = Replace(after, before)
    restored = reverse.visit(copy.deepcopy(candidate))
    if reverse.count != 1 or ast.dump(restored) != ast.dump(original):
        raise ValueError('conversion AST outside explicit guard differs')
    ns = dict(namespace)
    ns['_attest_pose_contract_record'] = attest_record
    module = ast.fix_missing_locations(ast.Module(body=[candidate], type_ignores=[]))
    exec(compile(module, '<source-attested-fixture-convert>', 'exec'), ns)
    return ns['convert'], {'replaced_guard_expressions': 1,
                          'reverse_AST_matches_entire_original_convert': True,
                          'original_rigid_predicate_modified': False}


def fixture_manifest(path, expected_sha):
    if sha(path) != expected_sha:
        raise ValueError('fixture manifest SHA differs')
    value = json.loads(Path(path).read_bytes())
    if value.get('fixture') is not True:
        raise ValueError('real predictions are outside this fixture candidate')
    return value


def run_once(*, grant_path, grant_sha256, manifest, manifest_sha256, source, output):
    """Requires a future exact, single-use fixture grant before any numeric work."""
    if sha(grant_path) != grant_sha256:
        raise ValueError('grant SHA differs')
    grant = json.loads(Path(grant_path).read_bytes())
    expected = {
        'kind': 'direct_human_v2v_source_matrix_fixture_conversion_once_v1',
        'approved': True, 'adapter_sha256': sha(__file__),
        'contract_sha256': sha(P / 'candidate-contract.json'),
        'manifest_sha256': manifest_sha256,
        'output': str(Path(output).absolute()),
        'metric_execution_authorized': False,
        'real_prediction_cohort_admission_granted': False,
    }
    if (grant != expected or set(grant) != set(expected)
            or any(type(grant[k]) is not type(v) for k, v in expected.items())):
        raise ValueError('specific unconsumed fixture grant required')
    descriptor(json.loads((P / 'candidate-contract.json').read_bytes()))
    for path, key in ((WRAPPER, 'original_wrapper_sha256'), (ATTESTOR, 'attestor_sha256'),
                      (PINS, 'attestation_pins_sha256')):
        if sha(path) != CONTRACT[key]:
            raise ValueError('frozen source SHA differs')
    fixture_manifest(manifest, manifest_sha256)
    output = Path(output).absolute()
    if output.exists():
        raise ValueError('new fixture output required')
    # A persistent claim consumes the grant even if a later operation fails.
    claim = output.with_name(output.name + '.once-claim.json')
    with claim.open('x') as stream:
        json.dump(expected, stream, sort_keys=True)
    original = load_module(WRAPPER, '_frozen_native_wrapper_fixture')
    attestation = load_module(ATTESTOR, '_original_pose_fixture_attestation')
    attestor = attestation.OriginalPoseAttestor(PINS, CONTRACT['attestation_pins_sha256'])
    keys = set()

    def require_record(row):
        value = attestor.require_record(row, contract=CONTRACT['attestation_contract'])
        keys.add((row['sequence_id'], row['frame_key']))
        return value

    convert, proof = derive_convert(WRAPPER.read_text(), vars(original), require_record)
    convert(manifest, manifest_sha256, source, output)
    if len(keys) != 1993:
        raise ValueError('fixture conversion did not attest all original frames')
    attestor.recheck_sources()
    receipt_path = output / 'conversion-receipt.json'
    receipt = json.loads(receipt_path.read_bytes())
    receipt.update(wrapper_sha256=sha(__file__), original_wrapper_sha256=sha(WRAPPER),
                   fixture_control_only=True, generic_rigid_admission=False,
                   pose_representation_contract=CONTRACT,
                   source_attestation_bindings=attestor.source_bindings,
                   derived_conversion_proof=proof)
    receipt_path.rename(output / 'original-derived-conversion-receipt.json')
    original.write_json(receipt_path, receipt)
    result_path = output / 'manifest.json'
    result = json.loads(result_path.read_bytes())
    result['conversion_receipt']['sha256'] = sha(receipt_path)
    result_path.rename(output / 'original-derived-manifest.json')
    original.write_json(result_path, result)
    return {'fixture_control_only': True, 'metric_executed': False,
            'scientific_acceptance': False, 'manifest_sha256': sha(result_path)}
