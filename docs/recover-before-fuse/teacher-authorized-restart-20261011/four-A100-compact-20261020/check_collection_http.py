"""Transport controls only; does not contact ClearML or qualify real outputs."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from collect_sequences import download


class Response:
    status_code = 200

    def __init__(self, payload, encoding):
        self.payload = payload
        self.headers = {} if encoding is None else {"Content-Encoding": encoding}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.payload


class HTTP:
    def __init__(self, payload, encoding=None):
        self.response = Response(payload, encoding)

    def get(self, url, **kwargs):
        assert kwargs["headers"] == {"Accept-Encoding": "identity"}
        assert kwargs["allow_redirects"] is False
        return self.response


class TransportControls(unittest.TestCase):
    def test_registered_representation_and_failure_preservation(self):
        payload = b"registered artifact bytes"
        row = dict(uri="http://10.100.34.118:8081/fixture",
                   hash=hashlib.sha256(payload).hexdigest(), content_size=len(payload))
        with tempfile.TemporaryDirectory() as directory:
            for encoding in (None, "identity", "gzip"):
                with self.subTest(encoding=encoding):
                    path = Path(directory) / str(encoding)
                    if encoding == "gzip":
                        with self.assertRaises(AssertionError):
                            download(HTTP(payload, encoding), row, path)
                        self.assertFalse(path.exists())
                        self.assertFalse(path.with_name(path.name + ".partial").exists())
                    else:
                        download(HTTP(payload, encoding), row, path)
                        self.assertEqual(path.read_bytes(), payload)
            path = Path(directory) / "corrupt"
            with self.assertRaises(AssertionError):
                download(HTTP(b"!" + payload[1:]), row, path)
            self.assertFalse(path.exists())
            self.assertEqual(path.with_name(path.name + ".partial").read_bytes(),
                             b"!" + payload[1:])


if __name__ == "__main__":
    unittest.main()
