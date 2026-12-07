"""Synthetic integrity/capacity controls; no experiment artifacts or network."""
import hashlib
import io
import json
import tarfile
import unittest

from inventory_archive import inventory_verified


def archive(name='rank-0/0000/state.sqlite', body=b'sealed database bytes'):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode='w:gz') as tar:
        member = tarfile.TarInfo(name)
        member.size = len(body)
        tar.addfile(member, io.BytesIO(body))
    return out.getvalue()


def verify(raw, **overrides):
    contract = dict(expected_bytes=len(raw),
                    expected_sha256=hashlib.sha256(raw).hexdigest(),
                    max_members=10, max_unpacked_bytes=1024)
    contract.update(overrides)
    return inventory_verified(io.BytesIO(raw), **contract)


class InventoryControls(unittest.TestCase):
    def test_full_member_and_archive_identity_without_extraction(self):
        raw = archive()
        result = verify(raw)
        self.assertEqual(result['files'], [{
            'name': 'rank-0/0000/state.sqlite', 'bytes': 21,
            'sha256': hashlib.sha256(b'sealed database bytes').hexdigest()}])
        self.assertEqual(result['extracted_bytes'], 0)
        self.assertFalse(result['scientific_acceptance'])

    def test_member_header_exceeding_cap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unpacked byte limit'):
            verify(archive(), max_unpacked_bytes=20)

    def test_complete_stream_hash_is_required(self):
        with self.assertRaisesRegex(ValueError, 'archive size/SHA mismatch'):
            verify(archive(), expected_sha256='0' * 64)

    def test_unsafe_member_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsafe or duplicate'):
            verify(archive('../state.sqlite'))

    def test_trailing_bytes_are_in_archive_identity(self):
        raw = archive()
        with self.assertRaisesRegex(ValueError, 'archive size/SHA mismatch'):
            verify(raw + b'trailing', expected_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    unittest.main()
