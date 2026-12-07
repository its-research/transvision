import os
import tempfile
import time
import unittest
from guarded_input_stream_candidate import send_stream


class StreamControls(unittest.TestCase):
    def pipe(self):
        pair = os.pipe()
        for fd in pair:
            self.addCleanup(os.close, fd)
        return pair

    def source(self, raw):
        file = tempfile.TemporaryFile()
        self.addCleanup(file.close)
        file.write(raw)
        file.seek(0)
        return file.fileno()

    def test_exact_bytes_and_flags_restored(self):
        source = self.source(b'abc')
        read, write = self.pipe()
        self.assertEqual(send_stream(source, write, 3, time.time()+1), 3)
        self.assertEqual(os.read(read, 3), b'abc')
        self.assertTrue(os.get_blocking(source))
        self.assertTrue(os.get_blocking(write))

    def test_truncated(self):
        read, write = self.pipe()
        with self.assertRaisesRegex(ValueError, 'truncated'):
            send_stream(self.source(b'ab'), write, 3, time.time()+1)
        self.assertEqual(os.read(read, 2), b'ab')

    def test_extra_bytes(self):
        _, write = self.pipe()
        with self.assertRaisesRegex(ValueError, 'exceeds'):
            send_stream(self.source(b'abcd'), write, 3, time.time()+1)

    def test_source_stall_deadline(self):
        source, _ = self.pipe()
        _, write = self.pipe()
        with self.assertRaisesRegex(TimeoutError, 'source'):
            send_stream(source, write, 3, time.time()+0.02)

    def test_destination_stall_deadline(self):
        _, write = self.pipe()
        os.set_blocking(write, False)
        try:
            while True:
                os.write(write, b'x'*4096)
        except BlockingIOError:
            pass
        with self.assertRaisesRegex(TimeoutError, 'destination'):
            send_stream(self.source(b'a'), write, 1, time.time()+0.02)
        self.assertFalse(os.get_blocking(write))

    def test_bound_and_expired(self):
        _, write = self.pipe()
        with self.assertRaises(ValueError):
            send_stream(self.source(b''), write, 128*1024**2+1, time.time()+1)
        with self.assertRaises(TimeoutError):
            send_stream(self.source(b'a'), write, 1, time.time()-1)


if __name__ == '__main__':
    unittest.main()
