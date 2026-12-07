"""Offline-only controls for the conditional 0037 controller; no SSH or container runs."""
from pathlib import Path
import ast
import copy
import hashlib
import importlib.util
import json
import tempfile

HERE = Path(__file__).resolve().parent
CONTROLLER = HERE / 'control_first0037_after_isolated0030_once.py'
MANIFEST = HERE / 'source-stage-manifest.json'
RECEIPT = HERE / 'isolated0030-dependency-offline-controls-v2.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def main():
    assert not RECEIPT.exists()
    spec = importlib.util.spec_from_file_location('controller', CONTROLLER)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    tree = ast.parse(controller.REMOTE)
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'check_isolated0030')
    stage_line = next(x.lineno for x in tree.body if isinstance(x, ast.If)
                      and ast.unparse(x.test) == "mode == 'stage'" and 'root.mkdir()' in ast.unparse(x))
    check_line = next(x.lineno for x in tree.body if isinstance(x, ast.Expr) and ast.unparse(x.value) == 'check_isolated0030(p)')
    assert check_line < stage_line
    local_tree = ast.parse(CONTROLLER.read_text())
    main_fn = next(x for x in local_tree.body if isinstance(x, ast.FunctionDef) and x.name == 'main')
    statements = ast.unparse(main_fn)
    assert statements.index('assert a.qualified0030') < statements.index("'-local-once-request.json'")
    assert statements.index('isolated_full_trajectory_child_verified') < statements.index("'-local-once-request.json'")
    manifest = json.loads(MANIFEST.read_bytes())
    assert manifest['sequence'] == '0037' and len(manifest['files']) == 18
    for item in manifest['files']:
        source = Path(item['source'])
        assert source.is_file() and not any(x.is_symlink() for x in (source, *source.parents))
        assert source.stat().st_size == item['bytes'] and sha(source) == item['sha256']
    assert sum(x['bytes'] for x in manifest['files']) == 285915558

    cases = []
    with tempfile.TemporaryDirectory(prefix='0037-dependency-controls-') as tmp:
        root = Path(tmp) / 'rbf-original1337-0030-trajectory-isolation-20261028'
        verification = root / 'output' / 'verification'
        verification.mkdir(parents=True)
        state = {'Status': 'exited', 'Running': False, 'ExitCode': 0}

        class FakeSubprocess:
            @staticmethod
            def check_output(command, text):
                assert command == ['docker', 'inspect', root.name + '-numeric'] and text
                return json.dumps([{'State': state}])

        def fake_path(value):
            assert value == '/home/lbin/rbf-original1337-0030-trajectory-isolation-20261028'
            return root

        ns = {'json': json, 'Path': fake_path, 'subprocess': FakeSubprocess, 'sha': sha}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), '<offline-guard>', 'exec'), ns)
        guard = ns['check_isolated0030']
        report = {'sequence_id': '0030', 'original_database_sha256': 'source-db'}
        child = {'kind': 'original_complete_trajectory_isolated_v1', 'status': 'completed'}
        factors = {'sequence': '0030', 'original_database_SHA': 'source-db',
                   'factor_report': {'rows': 3299, 'atol': 1e-4, 'rtol': 1e-4}}
        def write(name, value):
            (verification / name).write_text(json.dumps(value, sort_keys=True))
        write('sequence-numeric-result.json', report)
        write('trajectory-child-result.json', child)
        write('original-factors.json', factors)
        terminal = {'status': 'completed', 'sequence_numeric_passed': True,
                    'verified_scratch_released': True, 'contract_sha256': 'contract',
                    'numeric_result_sha256': sha(verification / 'sequence-numeric-result.json')}
        write('terminal.json', terminal)
        prior = {'contract_SHA': 'contract', 'target_report_SHA': terminal['numeric_result_sha256'],
                 'trajectory_child_report_SHA': sha(verification / 'trajectory-child-result.json'),
                 'original_factor_report': copy.deepcopy(factors['factor_report'])}
        guard({'qualified0030': prior})
        cases.append('qualified_isolated_0030_accepted')

        def rejected(name, mutate, restore):
            mutate()
            try:
                guard({'qualified0030': prior})
            except (AssertionError, KeyError, FileNotFoundError):
                cases.append(name)
            else:
                raise AssertionError(name + ' was not rejected')
            finally:
                restore()

        rejected('running_container_rejected', lambda: state.update(Running=True), lambda: state.update(Running=False))
        rejected('failed_container_rejected', lambda: state.update(ExitCode=1), lambda: state.update(ExitCode=0))
        rejected('unreleased_scratch_rejected', lambda: write('terminal.json', {**terminal, 'verified_scratch_released': False}), lambda: write('terminal.json', terminal))
        rejected('incomplete_terminal_rejected', lambda: write('terminal.json', {**terminal, 'status': 'running'}), lambda: write('terminal.json', terminal))
        rejected('contract_mismatch_rejected', lambda: write('terminal.json', {**terminal, 'contract_sha256': 'wrong'}), lambda: write('terminal.json', terminal))
        rejected('target_tamper_rejected', lambda: write('sequence-numeric-result.json', {**report, 'original_database_sha256': 'changed'}), lambda: write('sequence-numeric-result.json', report))
        rejected('trajectory_tamper_rejected', lambda: write('trajectory-child-result.json', {'status': 'changed'}), lambda: write('trajectory-child-result.json', child))
        rejected('factor_rows_mismatch_rejected', lambda: write('original-factors.json', {**factors, 'factor_report': {**factors['factor_report'], 'rows': 3298}}), lambda: write('original-factors.json', factors))
        rejected('factor_source_mismatch_rejected', lambda: write('original-factors.json', {**factors, 'original_database_SHA': 'wrong'}), lambda: write('original-factors.json', factors))
        rejected('missing_factor_rejected', lambda: (verification / 'original-factors.json').unlink(), lambda: write('original-factors.json', factors))

    receipt = {'kind': 'offline_dependency_controls_only', 'controller': str(CONTROLLER),
               'controller_sha256': sha(CONTROLLER), 'stage_manifest_sha256': sha(MANIFEST),
               'staged_sources_fully_sha_verified_locally': 18, 'source_bytes': 285915558,
               'guard_runs_before_remote_stage': True, 'local_qualification_precedes_once_marker': True,
               'cases': cases, 'no_ssh': True, 'no_container': True, 'no_numeric_acceptance': True,
               '0030_and_0037_unmodified': True}
    with RECEIPT.open('x') as f:
        json.dump(receipt, f, indent=2)
        f.write('\n')
    print(json.dumps({'receipt': str(RECEIPT), 'sha256': sha(RECEIPT), 'cases': len(cases)}))


if __name__ == '__main__':
    main()
