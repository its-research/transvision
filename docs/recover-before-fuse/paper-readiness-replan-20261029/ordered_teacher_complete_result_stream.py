"""Unqualified Linux-only full-result stream controls; no experiment dispatch.

This records complete requests/results, not only aggregate error maxima. The
caller must retain the original oracle, admission and parent assertions.
"""
import hashlib
import json
from pathlib import Path
import sys


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


class CompleteResultStream:
    def __init__(self, path):
        if sys.platform != 'linux':
            raise RuntimeError('Linux execution required')
        self.path = Path(path)
        self.file = self.path.open('xb')
        self.count = 0
        self.closed = False
        self.digest = hashlib.sha256()

    def append(self, record, context, config, witness_refs, result):
        if self.closed:
            raise ValueError('closed result stream')
        refs = sorted(witness_refs)
        if (not refs or len(refs) != len(set(refs)) or
                any(type(x) is not str or len(x) != 64 or
                    any(c not in '0123456789abcdef' for c in x) for x in refs)):
            raise ValueError('complete distinct SHA witness references required')
        expected = sorted({record['probe_witness']['before_sha256'],
                           record['probe_witness']['after_sha256']})
        if refs != expected:
            raise ValueError('original before/after witness coverage required')
        row = {'ordinal': self.count, 'record': record, 'context': context,
               'config': config, 'witness_refs': refs, 'result': result}
        raw = canonical(row) + b'\n'
        self.file.write(raw)
        self.digest.update(raw)
        self.count += 1

    def close(self):
        if self.closed:
            raise ValueError('result stream already closed')
        self.file.flush()
        self.file.close()
        self.closed = True
        return {'complete_candidates': self.count,
                'stream_sha256': self.digest.hexdigest()}


def compare_complete_streams(left, right, expected_candidates):
    """Exact full-value equality, in addition to the original numeric tolerance.

    No error/timing fields are dropped. A mismatch is retained as a failure;
    callers must not replace this comparison with a rounded or aggregate check.
    """
    if sys.platform != 'linux' or type(expected_candidates) is not int or expected_candidates <= 0:
        raise ValueError('Linux and explicit positive candidate coverage required')
    digest = hashlib.sha256()
    with Path(left).open('rb') as a, Path(right).open('rb') as b:
        for ordinal in range(expected_candidates):
            x, y = a.readline(), b.readline()
            if not x or not y:
                raise ValueError(f'truncated candidate stream at {ordinal}')
            if x != y:
                raise ValueError(f'complete candidate mismatch at {ordinal}')
            row = json.loads(x)
            if (type(row.get('ordinal')) is not int or row['ordinal'] != ordinal or
                    set(row) != {'ordinal', 'record', 'context', 'config', 'witness_refs', 'result'} or
                    canonical(row) + b'\n' != x):
                raise ValueError(f'noncanonical or reordered candidate at {ordinal}')
            refs = row['witness_refs']
            expected = sorted({row['record']['probe_witness']['before_sha256'],
                               row['record']['probe_witness']['after_sha256']})
            if refs != expected:
                raise ValueError(f'incomplete candidate witnesses at {ordinal}')
            digest.update(x)
        if a.read(1) or b.read(1):
            raise ValueError('extra candidate records after declared coverage')
    return {'complete_candidates': expected_candidates,
            'complete_ordered_request_result_and_witness_bytes_equal': True,
            'stream_sha256': digest.hexdigest(),
            'original_numerical_oracles_replaced': False}
