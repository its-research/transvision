"""Unqualified observation adapters for the 1337 trajectory source family.

No module import, database open, process creation or experiment is performed
here. Caller must separately pin this source, the stream writer, original
numeric module and pool/trajectory sources before use on Linux.
"""
from contextlib import contextmanager
from copy import deepcopy
import sys


@contextmanager
def record_original_numeric_calls(numeric, stream):
    """Invoke the original numeric function once, with its original witness.

    Capture actual witness accesses without inventing or supplying a result.
    This temporary binding is only for a fresh isolated baseline process.
    """
    if sys.platform != 'linux':
        raise RuntimeError('Linux execution required')
    original = numeric.verify_candidate

    def recorded(record, context, config, witness):
        inputs = deepcopy((record, context, config))
        refs = set()

        def observed_witness(key):
            value = witness(key)
            refs.add(key)
            return value

        result = original(record, context, config, observed_witness)
        stream.append(*inputs, refs, result)
        return result

    numeric.verify_candidate = recorded
    try:
        yield
    finally:
        # Never silently overwrite a concurrent or nested change.
        if numeric.verify_candidate is not recorded:
            raise RuntimeError('numeric binding changed during baseline recording')
        numeric.verify_candidate = original


class RecordingSelection:
    def __init__(self, selection, records, context, config, stream):
        self.selection = selection
        self.records = deepcopy(records)
        self.context = deepcopy(context)
        self.config = deepcopy(config)
        self.stream = stream
        self.index = 0

    def __enter__(self):
        self.selection.__enter__()
        return self

    def result(self, record):
        # The original pool still checks record identity/order, worker source,
        # complete input digest and actual before/after witness reference set.
        result = self.selection.result(record)
        expected = self.records[self.index]
        refs = {expected['probe_witness']['before_sha256'],
                expected['probe_witness']['after_sha256']}
        self.stream.append(expected, self.context, self.config, refs, result)
        self.index += 1
        return result

    def __exit__(self, kind, value, traceback):
        return self.selection.__exit__(kind, value, traceback)


class RecordingPool:
    """Observe accepted results; original pool owns validation and shutdown."""
    def __init__(self, admitted_pool, stream):
        if sys.platform != 'linux':
            raise RuntimeError('Linux execution required')
        self.pool = admitted_pool
        self.stream = stream

    def selection(self, records, context, config):
        selection = self.pool.selection(records, context, config)
        return RecordingSelection(selection, records, context, config, self.stream)

    def assert_complete_parent_refs(self, refs):
        return self.pool.assert_complete_parent_refs(refs)
