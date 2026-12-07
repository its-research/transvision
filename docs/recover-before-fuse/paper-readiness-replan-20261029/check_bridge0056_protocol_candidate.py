"""Unexecuted Linux-only synthetic checks; no Docker, DB, model or oracle."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import bridge0056_original_controller_on112_candidate as b


class Protocol(unittest.TestCase):
    def test_header_then_exact_payload(self):
        r = b.OriginalWireInput(b'{}\n', io.BytesIO(b'abc'))
        self.assertEqual(r.buffer.readline(), b'{}\n')
        self.assertEqual(r.read(2), b'ab')
        self.assertEqual(r.read(2), b'c')
        self.assertEqual(r.read(1), b'')

    def test_second_header_rejected(self):
        r = b.OriginalWireInput(b'{}\n', io.BytesIO(b''))
        r.readline()
        with self.assertRaises(AssertionError):
            r.readline()

    def test_payload_before_header_rejected(self):
        with self.assertRaises(AssertionError):
            b.OriginalWireInput(b'{}\n', io.BytesIO(b'x')).read(1)

    def test_missing_newline_rejected(self):
        with self.assertRaises(AssertionError):
            b.OriginalWireInput(b'{}', io.BytesIO(b''))

    def test_extra_header_line_rejected(self):
        with self.assertRaises(AssertionError):
            b.OriginalWireInput(b'{}\n{}\n', io.BytesIO(b''))

    def test_modified_controller_rejected(self):
        with self.assertRaises(AssertionError):
            b.original_parts(b'REMOTE="synthetic"\n')

    def test_modified_manifest_rejected(self):
        with self.assertRaises(AssertionError):
            b.payload_for('stage', b'{}', {}, lambda *a: None)

    def example(self):
        r = dict(sequence='0072', seed=1337, events=143, factor_rows=6397,
                 actual_container_exit_code=0, actual_SSH_exit_code=0,
                 semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4])
        for key in ('all_small_outputs_and_source_SHA_read_back',
                    'source_gzip_full_SHA_reread_on112',
                    'registered_original_archive_size_SHA_refreshed',
                    'all7_original_source_members_current_SHA_reread',
                    'original_six_numeric_oracles_passed', 'source_preserved'):
            r[key] = True
        s = dict(sequence='0072', all7_full_source_SHA_passed_on112=True,
                 files=[{} for _ in range(7)], successful_numeric_container_id=b.NUMERIC_CONTAINER,
                 Mac_computation=False, remote_payload_saved=False)
        return r, s

    def call_predecessor(self, r, s, wrong_hash=False):
        with tempfile.TemporaryDirectory() as d:
            rp, sp = Path(d) / 'receipt.json', Path(d) / 'source.json'
            raw, src = json.dumps(r).encode(), json.dumps(s).encode()
            rp.write_bytes(raw)
            sp.write_bytes(src)
            b.predecessor(rp, '0' * 64 if wrong_hash else b.digest(raw), sp, b.digest(src))

    def test_synthetic_predecessor_protocol_positive(self):
        self.call_predecessor(*self.example())

    def test_wrong_receipt_sha_rejected(self):
        with self.assertRaises(AssertionError):
            self.call_predecessor(*self.example(), wrong_hash=True)

    def test_failed_predecessor_rejected(self):
        r, s = self.example()
        r['actual_container_exit_code'] = 1
        with self.assertRaises(AssertionError):
            self.call_predecessor(r, s)

    def test_incomplete_source_rejected(self):
        r, s = self.example()
        s['files'].pop()
        with self.assertRaises(AssertionError):
            self.call_predecessor(r, s)

    def test_wrong_sequence_rejected(self):
        r, s = self.example()
        r['sequence'] = '0033'
        with self.assertRaises(AssertionError):
            self.call_predecessor(r, s)

    def test_changed_tolerance_rejected(self):
        r, s = self.example()
        r['semantic_ATOL_RTOL'] = [1e-4, 1e-4]
        with self.assertRaises(AssertionError):
            self.call_predecessor(r, s)


if __name__ == '__main__':
    assert sys.platform == 'linux' and not sys.flags.optimize
    unittest.main()
