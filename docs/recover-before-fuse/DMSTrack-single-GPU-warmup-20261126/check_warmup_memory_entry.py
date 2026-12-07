"""Synthetic integration controls; no torch, database or author model import."""
import contextlib
import hashlib
import io
import sys
import unittest

from warmup_memory_entry import (CombinedObservation, execute_qualified,
                                 instrument_weight_validation, observed_phase)

SOURCE = b'''def observe_original_load(state):
    total = 0
    for key, tensor in state.items():
        total += tensor
    assert total == 6
    return state
value = {'a': 2, 'b': 4}
assert observe_original_load(value) is value
'''


class Observer:
    def __init__(self):
        self.events = []

    def sample(self, name, detail=None):
        self.events.append((name, detail))

    @contextlib.contextmanager
    def frame(self, sequence, frame):
        self.events.append(('memory_frame_before', (sequence, frame)))
        try:
            yield
        finally:
            self.events.append(('memory_frame_after', None))

    @contextlib.contextmanager
    def core(self):
        self.events.append(('memory_core_before', None))
        try:
            yield
        finally:
            self.events.append(('memory_core_after', None))


class Controls(unittest.TestCase):
    def compiled(self, source=SOURCE):
        return instrument_weight_validation(source, 'synthetic-entry.py', hashlib.sha256(source).hexdigest())

    def test_complete_weight_loop_and_same_return(self):
        observer = Observer()
        execute_qualified(self.compiled(), 'synthetic-entry.py', lambda name: observed_phase(observer, name))
        self.assertEqual([x[0] for x in observer.events],
                         ['original_weight_tensor_verification_before', 'original_weight_tensor_verification_after'])

    def test_source_tamper_rejected(self):
        with self.assertRaisesRegex(ValueError, 'SHA differs'):
            instrument_weight_validation(SOURCE + b'\n', 'fixture', hashlib.sha256(SOURCE).hexdigest())

    def test_reserved_name_rejected(self):
        with self.assertRaisesRegex(ValueError, 'reserved'):
            self.compiled(SOURCE + b'\n_rbf_memory_phase = None\n')

    def test_duplicate_validator_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique frozen weight validator'):
            self.compiled(SOURCE + b'\ndef observe_original_load(state):\n pass\n')

    def test_missing_validator_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique frozen weight validator'):
            self.compiled(SOURCE.replace(b'observe_original_load', b'changed_load'))

    def test_changed_iteration_rejected(self):
        with self.assertRaisesRegex(ValueError, 'tensor iteration differs'):
            self.compiled(SOURCE.replace(b'state.items()', b'state.values()'))

    def test_additional_loop_rejected(self):
        changed = SOURCE.replace(b'    return state', b'    for x in []:\n        pass\n    return state')
        with self.assertRaisesRegex(ValueError, 'unique frozen tensor verification loop'):
            self.compiled(changed)

    def test_phase_propagates_original_exception(self):
        observer = Observer()
        failure = LookupError('expected synthetic failure')
        with self.assertRaises(LookupError) as caught:
            with observed_phase(observer, 'fixture'):
                raise failure
        self.assertIs(caught.exception, failure)
        self.assertEqual(observer.events[-1], ('fixture_exception', {'type': 'LookupError'}))

    def test_main_module_restored_after_failure(self):
        previous = sys.modules.get('__main__')
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            execute_qualified(compile('raise RuntimeError("fixture")', 'fixture', 'exec'),
                              'fixture', lambda name: contextlib.nullcontext())
        self.assertIs(sys.modules.get('__main__'), previous)

    def test_frame_core_scopes_remain_nested(self):
        observer = Observer()

        class Timer:
            @contextlib.contextmanager
            def frame(self, sequence, frame):
                observer.events.append(('timer_frame_before', (sequence, frame)))
                try:
                    yield
                finally:
                    observer.events.append(('timer_frame_after', None))

            @contextlib.contextmanager
            def core(self):
                observer.events.append(('timer_core_before', None))
                try:
                    yield
                finally:
                    observer.events.append(('timer_core_after', None))

        adapter = CombinedObservation(observer, Timer())
        with adapter.frame('fixture', 2):
            with adapter.core():
                observer.events.append(('body', None))
        self.assertEqual([x[0] for x in observer.events], [
            'memory_frame_before', 'timer_frame_before', 'memory_core_before',
            'timer_core_before', 'body', 'timer_core_after', 'memory_core_after',
            'timer_frame_after', 'memory_frame_after'])

    def test_instrumented_exception_remains_original(self):
        source = SOURCE.replace(b'        total += tensor', b'        raise ArithmeticError("fixture failure")')
        observer = Observer()
        with self.assertRaisesRegex(ArithmeticError, 'fixture failure'):
            execute_qualified(self.compiled(source), 'fixture', lambda name: observed_phase(observer, name))
        self.assertEqual(observer.events[-1][0], 'original_weight_tensor_verification_exception')


if __name__ == '__main__':
    if sys.platform != 'linux':
        raise RuntimeError('execute controls on 216 only')
    unittest.main(verbosity=2)
