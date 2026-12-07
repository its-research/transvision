"""Synthetic orchestration tests; not numerical oracle qualification."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from verify_semantic_rank_candidate import consume_semantic_rank
from semantic_sequence_adapter_candidate import ORDER


def real_transport_case(mode):
    from check_bounded_rank_pipeline import fixture
    here = Path(__file__).resolve().parent
    extractor = here.parent / 'teacher-storage-candidate-20261014' / 'stream_archive.py'
    factor = here / 'verify_original_forest_rank_v2_candidate.py'
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix='rbf-real-transport-join-') as tmp:
        root = Path(tmp).resolve()
        raw, inputs = fixture(root / 'source', 0.01 if mode == 'bad_factor' else 0.0)
        inputs['plan'].update(world_size=1, final_refit_model_sha256='model')
        destination = root / 'scratch'
        report = root / 'receipt.json'
        called = []
        def oracle(name):
            def run(*args, **kwargs):
                called.append(name)
                if mode == 'bad_semantic' and name == 'conditional_action_search':
                    raise ValueError('synthetic semantic mismatch')
                return {'sequence_id': '0000', 'events': 1, 'observations': 1,
                        'rows': 1, 'states': 1, 'complete_original_sequence': True,
                        'all_203_features_and_world_state_values_bound_to_raw_cache': True,
                        'all_contexts_bound_to_exact_first_arrival_history': True}
            return run
        try:
            result = consume_semantic_rank(
                io.BytesIO(raw), destination,
                transport_options=dict(archive_bytes=len(raw),
                    archive_sha256=hashlib.sha256(raw).hexdigest(),
                    max_unpacked_bytes=1024**2, max_members=20, free_reserve_bytes=0,
                    extractor_path=extractor, extractor_sha256=digest(extractor)),
                factor_verifier_path=factor, factor_verifier_sha256=digest(factor),
                factor_inputs=inputs, admission=SimpleNamespace(events=inputs['groups']),
                oracles={name: oracle(name) for name in ORDER}, observer=lambda v: None,
                report_path=report)
        except (ValueError, AssertionError):
            assert mode != 'success' and destination.exists() and not report.exists()
            if mode == 'bad_factor':
                assert not called
            return {'real_transport_case': mode, 'failed_scratch_preserved': True}
        assert mode == 'success' and called == list(ORDER) and not destination.exists()
        proof = json.loads(report.read_text())
        assert json.loads(result.read_text())['verification_receipt_sha256'] == digest(report)
        assert proof['verification']['sequences'][0]['semantic_checks']['all_five_frozen_oracles_returned']
        assert proof['verification']['final_model_sha256'] == 'model'
        assert proof['verification']['verifier_sha256'] == digest(factor)
        return {'real_transport_case': mode, 'durable_semantics_before_release': True}


def case(mode):
    with tempfile.TemporaryDirectory(prefix='rbf-semantic-join-') as tmp:
        parent = Path(tmp).resolve()
        root = parent / 'scratch'
        directory = root / 'rank-0' / '0000'
        directory.mkdir(parents=True)
        db = directory / 'state.sqlite'
        db.write_bytes(b'fake database for orchestration only')
        digest = hashlib.sha256(db.read_bytes()).hexdigest()
        receipt = {'databases': {'0000': {'path': 'state.sqlite', 'sha256': digest}},
                   'files': {'state.sqlite': digest}}
        if mode == 'escape':
            receipt['databases']['0000']['path'] = '../other.sqlite'
        (directory / 'receipt.json').write_text(json.dumps(receipt))
        files = [{'name': p.relative_to(root).as_posix(), 'bytes': p.stat().st_size,
                  'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                 for p in directory.iterdir()]
        storage = {'stored_member_byte_readback': True, 'destination': str(root),
                   'destination_device': root.stat().st_dev,
                   'destination_inode': root.stat().st_ino, 'files': files,
                   'archive_sha256': 'f' * 64}
        row = {'sequence_id': '0000', 'events': 1, 'nodes': 0,
               'database_sha256': digest}
        if mode == 'coverage':
            row['sequence_id'] = '0001'
        factor = parent / 'fixture_factor.py'
        factor.write_text('def verify_rank(*args, **kwargs):\n return ' + repr([row]) + '\n')
        called = []

        def oracle(name):
            def run(*args, **kwargs):
                called.append(name)
                if mode == 'oracle_failure' and name == 'fresh_state':
                    raise ValueError('synthetic oracle failure')
                return {'sequence_id': '0000', 'events': 1, 'observations': 0,
                        'rows': 0, 'states': 0, 'complete_original_sequence': True,
                        'all_203_features_and_world_state_values_bound_to_raw_cache': True,
                        'all_contexts_bound_to_exact_first_arrival_history': True}
            return run
        report = parent / 'result.json'
        plan = {'world_size': 1, 'final_refit_model_sha256': 'model'}
        inputs = {'rank': 0, 'world': 1, 'plan': plan,
                  'checkpoint': {'model_sha256': 'model'}}
        if mode == 'wrong_world':
            plan['world_size'] = 2
        if mode == 'wrong_model':
            inputs['checkpoint']['model_sha256'] = 'another_model'
        with patch('bounded_rank_transport_candidate.transport', return_value=storage):
            try:
                result = consume_semantic_rank(
                    io.BytesIO(), root, transport_options={}, factor_verifier_path=factor,
                    factor_verifier_sha256=hashlib.sha256(factor.read_bytes()).hexdigest(),
                    factor_inputs=inputs,
                    admission=SimpleNamespace(events={'0000': [{}]}),
                    oracles={name: oracle(name) for name in ORDER},
                    observer=lambda value: None, report_path=report)
            except ValueError:
                assert mode != 'success'
                assert root.exists() and db.exists() and not report.exists()
                if mode in ('wrong_world', 'wrong_model'):
                    assert not called
                return {'case': mode, 'failure_preserved_scratch': True}
        assert mode == 'success' and called == list(ORDER)
        assert not root.exists() and result.exists()
        verification = json.loads(report.read_text())['verification']
        assert verification['all_rank_sequences_five_oracles_returned']
        assert not verification['full_forest_accepted']
        assert verification['plan_sha256'] == hashlib.sha256(json.dumps(
            plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        assert verification['final_model_sha256'] == 'model'
        assert verification['verifier_sha256'] == hashlib.sha256(factor.read_bytes()).hexdigest()
        for field, name in (('semantic_rank_verifier_sha256', 'verify_semantic_rank_candidate.py'),
                            ('semantic_sequence_adapter_sha256', 'semantic_sequence_adapter_candidate.py')):
            assert verification[field] == hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        return {'case': mode, 'all_five_called_before_release': True,
                'semantic_results_in_durable_receipt': True}


if __name__ == '__main__':
    print(json.dumps({'tests': [case(mode) for mode in
        ('success', 'oracle_failure', 'escape', 'coverage', 'wrong_world', 'wrong_model')],
        'real_transport_tests': [real_transport_case(mode) for mode in
            ('success', 'bad_factor', 'bad_semantic')],
        'synthetic_oracles': True, 'scientific_acceptance': False}))
