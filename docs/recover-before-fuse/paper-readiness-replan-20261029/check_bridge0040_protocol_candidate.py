"""UNEXECUTED Linux-only synthetic controls; no DB, Docker or oracle."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import bridge0040_original_controller_on112_candidate as b


class Protocol(unittest.TestCase):
    def test_exact_header_and_payload(self):
        stream = b.OriginalWireInput(b'{}\n', io.BytesIO(b'payload\x00\xff'))
        self.assertEqual(stream.buffer.readline(), b'{}\n')
        self.assertEqual(stream.read(3), b'pay')
        self.assertEqual(stream.read(), b'load\x00\xff')
        self.assertEqual(stream.read(1), b'')
        with self.assertRaises(AssertionError):
            stream.readline()

    def test_header_boundaries(self):
        for header in (b'{}', b'{}\n{}\n'):
            with self.subTest(header=header), self.assertRaises(AssertionError):
                b.OriginalWireInput(header, io.BytesIO(b''))
        with self.assertRaises(AssertionError):
            b.OriginalWireInput(b'{}\n', io.BytesIO(b'x')).read(1)

    def test_modified_original_sources_rejected(self):
        with self.assertRaises(AssertionError):
            b.original_parts(b'REMOTE="not the frozen source"\n')
        with self.assertRaises(AssertionError):
            b.payload_for('stage', b'{}', {}, lambda *args: None)

    def example(self):
        receipt = dict(sequence='0056', seed=1337, events=188, factor_rows=4964,
                       actual_container_exit_code=0, actual_SSH_exit_code=0,
                       semantic_ATOL_RTOL=[1e-8, 1e-8], factor_ATOL_RTOL=[1e-4, 1e-4])
        for key in ('all_small_outputs_and_source_SHA_read_back',
                    'source_gzip_full_SHA_reread_on112',
                    'registered_original_archive_size_SHA_refreshed',
                    'all7_original_source_members_current_SHA_reread',
                    'original_six_numeric_oracles_passed', 'source_preserved'):
            receipt[key] = True
        source = dict(sequence='0056', all7_full_source_SHA_passed_on112=True,
                      files=[{} for _ in range(7)], successful_numeric_container_id=b.PREDECESSOR_CID,
                      Mac_computation=False, remote_payload_saved=False)
        return receipt, source

    def check(self, receipt, source, wrong_receipt=False, wrong_source=False):
        with tempfile.TemporaryDirectory() as directory:
            rp, sp = Path(directory)/'receipt.json', Path(directory)/'source.json'
            raw, src = json.dumps(receipt).encode(), json.dumps(source).encode()
            rp.write_bytes(raw)
            sp.write_bytes(src)
            b.predecessor(rp, '0'*64 if wrong_receipt else b.digest(raw),
                          sp, '0'*64 if wrong_source else b.digest(src))

    def test_synthetic_predecessor_protocol_positive(self):
        # Empty synthetic file records test protocol only, not real sources.
        self.check(*self.example())

    def test_SHA_tampering_rejected(self):
        for flags in ((True, False), (False, True)):
            with self.subTest(flags=flags), self.assertRaises(AssertionError):
                self.check(*self.example(), *flags)

    def test_failed_or_partial_predecessor_rejected(self):
        mutations = (
            ('actual_container_exit_code', 1), ('actual_SSH_exit_code', 1),
            ('events', 187), ('factor_rows', 4963), ('sequence', '0072'),
            ('original_six_numeric_oracles_passed', False),
            ('source_preserved', False), ('all7_original_source_members_current_SHA_reread', False),
            ('semantic_ATOL_RTOL', [1e-4, 1e-4]), ('factor_ATOL_RTOL', [1e-3, 1e-3]))
        for key, value in mutations:
            r, s = self.example()
            r[key] = value
            with self.subTest(field=key), self.assertRaises(AssertionError):
                self.check(r, s)

    def test_wrong_source_identity_rejected(self):
        mutations = (('sequence', '0072'), ('successful_numeric_container_id', 'wrong'),
                     ('Mac_computation', True), ('remote_payload_saved', True),
                     ('all7_full_source_SHA_passed_on112', False), ('files', [{}]*6))
        for key, value in mutations:
            r, s = self.example()
            s[key] = copy.deepcopy(value)
            with self.subTest(field=key), self.assertRaises(AssertionError):
                self.check(r, s)


if __name__ == '__main__':
    assert sys.platform == 'linux' and not sys.flags.optimize
    unittest.main()
