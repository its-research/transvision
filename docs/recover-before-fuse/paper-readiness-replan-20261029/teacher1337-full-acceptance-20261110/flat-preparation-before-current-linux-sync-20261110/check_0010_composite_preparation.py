"""Linux source/protocol review and synthetic rejection controls; no acceptance."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parent
OLD = Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
REPAIR = Path('/home/lbin/rbf-original1337-0010-factor-origin-repair-once-20261101')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    assert sys.platform == 'linux' and not sys.flags.optimize
    sys.dont_write_bytecode = True
    output = ROOT / '0010-composite-preparation-controls.json'
    assert not output.exists()
    adapter = load_module('composite_audit_candidate', ROOT / 'audit_0010_composite.py')
    mount_plan = json.loads((ROOT / '0094-index24-mount-plan.json').read_bytes())
    target = adapter.P / 'audit_collected_teacher1337_receipt.py'
    matches = [m for m in mount_plan['mounts'] if target.is_relative_to(m['destination'])]
    mount = max(matches, key=lambda m: len(Path(m['destination']).parts))
    path = Path(mount['source']) / target.relative_to(mount['destination'])
    ast_tree, transformation = adapter.transform(path.read_bytes())
    compile(ast_tree, '<synthetic-composite-audit>', 'exec', optimize=0)
    source = load_module('original_parser_source', ROOT / 'scoped_parse_source_reader.py')
    assert sha(ROOT / 'scoped_parse_source_reader.py') == adapter.PARSER_SHA
    source.BASE = OLD.parent
    pins = {}
    for f in sorted(OLD.rglob('*')):
        assert not f.is_symlink()
        if f.is_file() and f.stat().st_size <= 2 * 1024**2:
            pins[f.relative_to(OLD).as_posix()] = dict(bytes=f.stat().st_size, sha256=sha(f))
    parser_evidence = source.read_collected_source(OLD, pins)
    report = json.loads((OLD / 'output/verification/sequence-numeric-result.json').read_bytes())
    factor = json.loads((REPAIR / 'output/verification/original-factors.json').read_bytes())
    terminal = dict(kind='0010_explicit_two_component_terminal_v1',
                    original_numeric_container=adapter.FAILED, factor_repair_container=adapter.REPAIR,
                    original_numeric_exit_code=1, factor_repair_exit_code=0,
                    original_failed_attempt_preserved=True, same_single_numeric_attempt=False,
                    original_failed_scratch_preserved=True, original_scratch_released=False,
                    six_oracles_reexecuted=False, **adapter.PINS)
    # Synthetic source-closure flags only. These values are deliberately never
    # saved as source receipts and cannot execute the real audit or index join.
    fixture = dict(sequence='0010', collection_protocol='original_failed_six_plus_completed_factor_repair_v1',
                   actual_local_collection_exit_code=0, original_numeric_exit_code=1, factor_repair_exit_code=0,
                   legacy_SSH_transport_used=False, original_numeric_container=adapter.FAILED,
                   factor_repair_container=adapter.REPAIR, target_report_SHA=adapter.PINS['numeric_result_sha256'],
                   original_factor_report=factor['factor_report'],
                   original7_source_proof=dict(all7_full_source_SHA_passed_on112=True, exact_EOF=True),
                   source_client=dict(actual_client_exit_code=0, source_metadata_stable=True,
                                      Mac_SHA_or_numeric_computation=False))
    assert adapter.component_execution(fixture, terminal, report, factor) is True
    negatives = []
    mutations = [
        ('hide_original_failure', lambda p, t, r: p.update(original_numeric_exit_code=0)),
        ('fake_original_container_success', lambda p, t, r: p.update(actual_container_exit_code=0)),
        ('fake_SSH_success', lambda p, t, r: p.update(actual_SSH_exit_code=0)),
        ('failed_repair', lambda p, t, r: p.update(factor_repair_exit_code=1)),
        ('failed_collection', lambda p, t, r: p.update(actual_local_collection_exit_code=1)),
        ('bool_collection_exit', lambda p, t, r: p.update(actual_local_collection_exit_code=False)),
        ('different_original_container', lambda p, t, r: t.update(original_numeric_container='0' * 64)),
        ('different_repair_container', lambda p, t, r: t.update(factor_repair_container='0' * 64)),
        ('bool_original_exit', lambda p, t, r: t.update(original_numeric_exit_code=True)),
        ('bool_repair_exit', lambda p, t, r: t.update(factor_repair_exit_code=False)),
        ('false_single_attempt', lambda p, t, r: t.update(same_single_numeric_attempt=True)),
        ('false_scratch_release', lambda p, t, r: t.update(original_scratch_released=True)),
        ('lost_failed_scratch', lambda p, t, r: t.update(original_failed_scratch_preserved=False)),
        ('different_factor_bytes', lambda p, t, r: t.update(factor_result_sha256='0' * 64)),
        ('different_original_failure_bytes', lambda p, t, r: t.update(original_failure_sha256='0' * 64)),
        ('fabricated_legacy_header', lambda p, t, r: r.update(unchanged_six_oracles_complete=True)),
        ('missing_source_SHA', lambda p, t, r: p['original7_source_proof'].update(all7_full_source_SHA_passed_on112=False)),
        ('missing_EOF', lambda p, t, r: p['original7_source_proof'].update(exact_EOF=False)),
        ('failed_client', lambda p, t, r: p['source_client'].update(actual_client_exit_code=1)),
        ('bool_client_exit', lambda p, t, r: p['source_client'].update(actual_client_exit_code=False)),
        ('changed_source', lambda p, t, r: p['source_client'].update(source_metadata_stable=False))]
    for name, mutate in mutations:
        p, t, r = copy.deepcopy((fixture, terminal, report))
        mutate(p, t, r)
        try:
            adapter.component_execution(p, t, r, factor)
        except AssertionError:
            negatives.append(name)
        else:
            raise AssertionError('Required rejection missing: ' + name)
    code_pins = {}
    for name in ('audit_0010_composite.py', 'collect_0010_composite.py', 'a100_isolation_controller.py'):
        f = ROOT / name
        compile(f.read_bytes(), str(f), 'exec')
        code_pins[name] = dict(bytes=f.stat().st_size, sha256=sha(f))
    value = dict(transformation=transformation, actual_existing_parser_source_readback=parser_evidence,
                 synthetic_component_positive_passed=True, synthetic_component_negative_cases=negatives,
                 code_pins=code_pins, real_source7_transfer_started=False,
                 real_composite_collection_called=False, index_join_called=False,
                 numerical_oracles_reexecuted=False, full46_accepted=False)
    with output.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps(value))


if __name__ == '__main__':
    main()
