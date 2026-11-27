import hashlib
import gzip
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from stream_registered_archive import stage_archive


def spec(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def packed(files, symlink=None):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name, content in files:
            row = tarfile.TarInfo(name)
            row.size = len(content)
            archive.addfile(row, io.BytesIO(content))
        if symlink:
            row = tarfile.TarInfo(symlink)
            row.type, row.linkname = tarfile.SYMTYPE, "/tmp/unsafe"
            archive.addfile(row)
    return data.getvalue()


class StreamingArchiveSafety(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.files = [("0000/audit.jsonl", b'{"event":0}\n'),
                      ("0000/sequence-0.sqlite", b"synthetic-not-an-experiment\n" * 10)]
        self.manifest = {name: spec(value) for name, value in self.files}

    def tearDown(self):
        self.temp.cleanup()

    def run_stream(self, raw, manifest=None, registered=None):
        return stage_archive(io.BytesIO(raw), self.root / "new",
                             registered=registered or spec(raw),
                             members=manifest or self.manifest)

    def test_complete_source_retains_no_compressed_copy(self):
        result = self.run_stream(packed(self.files))
        self.assertTrue(result["gzip_eof_verified"] and result["raw_eof_verified"])
        self.assertEqual(result["members"], self.manifest)
        for name, content in self.files:
            self.assertEqual((self.root / "new" / name).read_bytes(), content)
        self.assertEqual({str(p.relative_to(self.root / "new")) for p in (self.root / "new").rglob("*") if p.is_file()},
                         {*self.manifest, "stream-attempt.json", "stream-complete.json"})

    def test_missing_final_member_is_not_complete(self):
        with self.assertRaises(ValueError):
            self.run_stream(packed(self.files[:-1]))
        self.assertFalse((self.root / "new/stream-complete.json").exists())

    def test_truncated_stream_preserves_failure_evidence(self):
        raw = packed(self.files)
        with self.assertRaises((ValueError, EOFError, tarfile.ReadError)):
            self.run_stream(raw[:-4], registered=spec(raw))
        failure = json.loads((self.root / "new/stream-failure.json").read_text())
        self.assertFalse(failure["complete_byte_readback"])

    def test_bad_member_digest_is_rejected(self):
        bad = dict(self.manifest)
        bad[self.files[0][0]] = spec(b"different")
        with self.assertRaises(ValueError):
            self.run_stream(packed(self.files), manifest=bad)

    def test_extra_and_duplicate_members_are_rejected(self):
        for files in [self.files + [("0000/unregistered", b"extra")],
                      self.files + [self.files[0]]]:
            with self.subTest(files=files):
                with tempfile.TemporaryDirectory() as parent:
                    with self.assertRaises(ValueError):
                        raw = packed(files)
                        stage_archive(io.BytesIO(raw), Path(parent).resolve() / "new",
                                      registered=spec(raw), members=self.manifest)

    def test_symlink_and_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            self.run_stream(packed(self.files, "0000/link"))
        with self.assertRaises(ValueError):
            stage_archive(io.BytesIO(b"x"), self.root / "traversal",
                          registered=spec(b"x"), members={"../outside": spec(b"x")})
        self.assertFalse((self.root / "traversal").exists())

    def test_archive_digest_and_tail_are_checked(self):
        raw = packed(self.files)
        wrong = spec(raw)
        wrong["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.run_stream(raw, registered=wrong)

    def test_correctly_hashed_invalid_tar_tail_is_still_rejected(self):
        decoded = gzip.decompress(packed(self.files))
        malformed = gzip.compress(decoded + b"X" * 512)
        with self.assertRaises(ValueError):
            self.run_stream(malformed)

    def test_correctly_hashed_short_tar_tail_is_rejected(self):
        decoded = gzip.decompress(packed(self.files))
        malformed = gzip.compress(decoded + b"X" * 123)
        with self.assertRaises(ValueError):
            self.run_stream(malformed)

    def test_concatenated_gzip_cannot_hide_an_extra_tar_member(self):
        raw = packed(self.files) + packed([("0000/extra", b"unregistered")])
        with self.assertRaises(ValueError):
            self.run_stream(raw)

    def test_directory_payload_is_rejected(self):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            row = tarfile.TarInfo("0000")
            row.type, row.size = tarfile.DIRTYPE, 512
            archive.addfile(row, io.BytesIO(b"\x00" * 512))
        raw = data.getvalue() + packed(self.files)
        with self.assertRaises(ValueError):
            self.run_stream(raw)

    def test_refuses_overwrite_of_partial_attempt(self):
        (self.root / "new").mkdir()
        sentinel = self.root / "new/protected"
        sentinel.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.run_stream(packed(self.files))
        self.assertEqual(sentinel.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
