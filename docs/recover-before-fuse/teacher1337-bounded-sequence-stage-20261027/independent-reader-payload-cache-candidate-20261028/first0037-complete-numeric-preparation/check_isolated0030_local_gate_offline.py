"""Exercise the local 0037 stage gate without allowing markers, SSH, or container starts."""
from pathlib import Path
from unittest import mock
import copy
import hashlib
import importlib.util
import json
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CONTROLLER = HERE / 'control_first0037_after_isolated0030_once.py'
AUTH = HERE / 'direct-human-first0037-stage-and-complete-numeric-once.json'
RECEIPT = HERE / 'isolated0030-local-once-gate-offline-controls-v2.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class WouldWriteMarker(Exception):
    pass


def main():
    assert not RECEIPT.exists()
    marker = HERE / 'stage-local-once-request.json'
    assert not marker.exists()
    spec = importlib.util.spec_from_file_location('controller_local_test', CONTROLLER)
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)
    cases = []
    real_open = Path.open

    def guarded_open(path, mode='r', *args, **kwargs):
        if any(x in mode for x in 'wax+'):
            assert path == marker, 'unexpected write before once marker'
            raise WouldWriteMarker()
        return real_open(path, mode, *args, **kwargs)

    with tempfile.TemporaryDirectory(prefix='0037-local-gate-test-', dir=HERE) as tmp:
        tmp = Path(tmp)
        target = tmp / 'result.json'
        target.write_text('{"fixture":true}\n')
        proof = tmp / 'proof.json'
        good = {'sequence': '0030', 'seed': 1337, 'events': 148, 'observations': 3299,
                'factor_rows': 3299, 'actual_container_exit_code': 0, 'actual_SSH_exit_code': 0,
                'original_six_numeric_oracles_passed': True, 'isolated_full_trajectory_child_verified': True,
                'all_small_outputs_and_source_SHA_read_back': True, 'source_gzip_full_SHA_reread_on112': True,
                'registered_original_archive_size_SHA_refreshed': True, 'all7_original_source_members_current_SHA_reread': True,
                'semantic_ATOL_RTOL': [1e-8, 1e-8], 'factor_ATOL_RTOL': [1e-4, 1e-4],
                'original_factor_report': {'rows': 3299, 'atol': 1e-4, 'rtol': 1e-4},
                'target_report': str(target), 'target_report_SHA': sha(target)}

        def trial(name, value=None, expected='reject', tamper_source=False):
            if value is not None:
                proof.write_text(json.dumps(value))
            argv = [str(CONTROLLER), 'stage', '--output', str(tmp / (name + '.json')),
                    '--authorization', str(AUTH), '--authorization-sha256', sha(AUTH)]
            if value is not None:
                argv.extend(['--qualified0030', str(proof)])
            manifest = json.loads((HERE / 'source-stage-manifest.json').read_bytes())
            tampered = Path(manifest['files'][0]['source'])
            real_sha = controller.sha
            def fake_sha(path):
                if tamper_source and Path(path) == tampered:
                    return '0' * 64
                return real_sha(path)
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(Path, 'open', guarded_open), \
                 mock.patch.object(controller, 'sha', side_effect=fake_sha), \
                 mock.patch.object(controller.subprocess, 'Popen', side_effect=AssertionError('SSH must not run')), \
                 mock.patch.object(controller.subprocess, 'run', side_effect=AssertionError('SSH must not run')):
                try:
                    controller.main()
                except WouldWriteMarker:
                    actual = 'would_write_once_marker'
                except (AssertionError, KeyError):
                    actual = 'reject'
                else:
                    raise AssertionError('local gate unexpectedly returned')
            assert actual == expected, (name, actual, expected)
            assert not marker.exists() and not (tmp / (name + '.json')).exists()
            cases.append(name)

        trial('missing_proof')
        for name, change in [
            ('wrong_sequence', {'sequence': '0037'}),
            ('missing_isolated_child', {'isolated_full_trajectory_child_verified': False}),
            ('failed_six_oracles', {'original_six_numeric_oracles_passed': False}),
            ('source_not_reread', {'all7_original_source_members_current_SHA_reread': False}),
            ('wrong_semantic_tolerance', {'semantic_ATOL_RTOL': [1e-6, 1e-6]}),
            ('wrong_factor_rows', {'factor_rows': 3298}),
            ('wrong_target_SHA', {'target_report_SHA': '0' * 64}),
        ]:
            value = copy.deepcopy(good)
            value.update(change)
            trial(name, value)
        trial('tampered_stage_source_rejected_before_marker', good, tamper_source=True)
        trial('valid_mock_proof_reaches_marker_without_writing', good, 'would_write_once_marker')
    assert not marker.exists()
    result = {'kind': 'offline_local_once_gate_controls_only', 'controller_sha256': sha(CONTROLLER),
              'authorization_sha256': sha(AUTH), 'cases': cases, 'markers_created': False,
              'no_ssh': True, 'no_container': True, 'no_numeric_acceptance': True}
    with RECEIPT.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'receipt': str(RECEIPT), 'sha256': sha(RECEIPT), 'cases': len(cases)}))


if __name__ == '__main__':
    main()
