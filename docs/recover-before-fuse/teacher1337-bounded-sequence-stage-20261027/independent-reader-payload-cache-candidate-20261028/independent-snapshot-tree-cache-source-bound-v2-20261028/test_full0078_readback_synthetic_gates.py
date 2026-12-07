"""Offline positive and negative controls for the postcompletion readback.

Synthetic metadata and digest files only; this does not execute a numeric
oracle and does not claim that the real 0078 comparison has completed.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import tempfile

HERE = Path(__file__).resolve().parent
VERIFY = HERE / 'verify_full0078_trajectory_comparison.py'
EXPECTED = 'f07bdb338b12b7d88cee0995aff0ebf10f4fe3a5134cf1c50925ae3a7cd2294c'
OUT = HERE / 'full0078-readback-synthetic-gate-controls.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, sort_keys=True))


def main():
    assert not OUT.exists() and sha(VERIFY) == EXPECTED
    spec = importlib.util.spec_from_file_location('verification_gate_control', VERIFY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    controls = {}
    with tempfile.TemporaryDirectory(prefix='rbf-0078-verify-', dir='/private/tmp') as tmp:
        root = Path(tmp)
        run = root / 'run'
        run.mkdir()
        runner, db, storage, reference, exit_path = (root / n for n in ('runner.py', 'db', 'storage.json', 'reference.json', 'exit.json'))
        runner.write_text('synthetic runner\n')
        db.write_bytes(b'synthetic compact database')
        raw_sha = hashlib.sha256(b'synthetic raw database').hexdigest()
        db_sha, runner_sha = sha(db), sha(runner)
        m.RUNNER, m.EXPECTED_RUNNER, m.DB, m.EXPECTED_DB, m.EXPECTED_RAW = runner, runner_sha, db, db_sha, raw_sha
        m.STORAGE, m.REF = storage, reference
        storage_value = {'source_sha256': raw_sha, 'compact_sha256': db_sha,
                         'all_original_witness_bytes_independently_equal': True,
                         'all_original_nonwitness_typed_tables_independently_equal': True}
        save(storage, storage_value)
        core = {'kind': 'synthetic', 'database_sha256': db_sha, 'events': 40, 'labels': 26352,
                'atol': 1e-8, 'rtol': 1e-8, 'max_abs_error': 0.0, 'elapsed_seconds': 1.0}
        ref_core = dict(core, database_sha256=raw_sha, elapsed_seconds=8.0)
        reference_value = {'original_database_sha256': raw_sha, 'unchanged_six_oracles_complete': True,
                           'numeric': {'targets': ref_core}}
        save(reference, reference_value)
        m.SOURCES = {storage: sha(storage), reference: sha(reference)}
        launch = {'entry_sha256': runner_sha, 'root': str(run), 'unified_exec_session': 1234}
        save(run / 'launch-receipt.json', launch)
        exit_value = {'session_id': 1234, 'exit_code': 0, 'source': 'unified_exec_session_final_completion'}
        save(exit_path, exit_value)
        digests = b''.join(hashlib.sha256(str(i).encode()).digest() for i in range(26352))
        a, b = (run / (name + '-per-label-digests.bin') for name in ('baseline', 'candidate'))
        a.write_bytes(digests)
        b.write_bytes(digests)
        rows = {}
        for mode in ('baseline', 'candidate'):
            rows[mode] = {'mode': mode, 'frozen_result': dict(core, elapsed_seconds=1.0 if mode == 'baseline' else 2.0),
                          'labels_digest_sha256': sha(a), 'wall_seconds': 1.0, 'cpu_seconds': 0.9,
                          'cache': None if mode == 'baseline' else {'hits': 1}}
            save(run / (mode + '-result.json'), rows[mode])
        report = {'entry_sha256': runner_sha, 'input_database_sha256': db_sha, 'original_database_sha256': raw_sha,
                  'events': 40, 'labels': 26352, 'per_label_frozen_return_digests_all_equal': True,
                  'baseline': rows['baseline'], 'candidate': rows['candidate'],
                  'full_six_oracle_acceptance': False, 'candidate_installed_in_production': False}
        save(run / 'full-trajectory-comparison.json', report)

        def call(name, should_pass):
            output = root / (name + '.json')
            sys.argv = ['verify', '--run-dir', str(run), '--exit-observation', str(exit_path), '--output', str(output)]
            try:
                m.main()
            except (AssertionError, FileNotFoundError):
                assert not should_pass and not output.exists(), name
            else:
                assert should_pass and output.exists(), name
                result = json.loads(output.read_text())
                assert result['events'] == 40 and result['labels'] == 26352
                assert not result['full_teacher_or_six_oracle_acceptance']
            controls[name] = True

        call('valid', True)
        save(exit_path, dict(exit_value, exit_code=9))
        call('nonzero_exit_rejected', False)
        save(exit_path, exit_value)
        save(exit_path, dict(exit_value, session_id=9999))
        call('wrong_session_rejected', False)
        save(exit_path, exit_value)
        b.write_bytes(bytes([digests[0] ^ 1]) + digests[1:])
        call('altered_label_digest_rejected', False)
        b.write_bytes(digests[:-32])
        call('truncated_digest_rejected', False)
        b.write_bytes(digests)
        report['full_six_oracle_acceptance'] = True
        save(run / 'full-trajectory-comparison.json', report)
        call('overclaimed_scope_rejected', False)
        report['full_six_oracle_acceptance'] = False
        save(run / 'full-trajectory-comparison.json', report)
        storage_value['all_original_witness_bytes_independently_equal'] = False
        save(storage, storage_value)
        m.SOURCES[storage] = sha(storage)
        call('unqualified_storage_rejected', False)
    result = {'kind': 'synthetic_0078_readback_gate_controls_only', 'verifier_sha256': EXPECTED,
              'controls': controls, 'positive_controls': 1, 'negative_controls': 6,
              'real_0078_comparison_finished': False, 'scientific_acceptance': False}
    with OUT.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({'controls': len(controls), 'output': str(OUT), 'sha256': sha(OUT)}))


if __name__ == '__main__':
    main()
