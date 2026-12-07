"""Bounded streaming decoder for one CRC64 XZ frame; original bytes are unchanged."""
import hashlib
import lzma


class StrictSingleXZReader:
    def __init__(self, stream, expected_decoded_bytes):
        assert type(expected_decoded_bytes) is int and expected_decoded_bytes >= 0
        self.stream = stream
        self.expected = expected_decoded_bytes
        self.decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
        self.decoded = 0
        self.encoded = 0
        self.encoded_SHA = hashlib.sha256()
        self.finished = False

    def read(self, count):
        assert type(count) is int and 0 <= count <= 16 * 1024**2
        if count == 0:
            return b''
        result = bytearray()
        while len(result) < count and not self.finished:
            if self.decoder.needs_input:
                raw = self.stream.read(1024**2)
                assert raw, 'truncated XZ stream, missing checked end marker'
                self.encoded += len(raw)
                self.encoded_SHA.update(raw)
            else:
                raw = b''
            # At most one byte beyond the exact range contract is decoded.
            maximum = min(count - len(result), self.expected - self.decoded + 1)
            assert maximum > 0, 'decoded bytes exceed original range contract'
            block = self.decoder.decompress(raw, max_length=maximum)
            self.decoded += len(block)
            assert self.decoded <= self.expected, 'extra decoded range bytes'
            result.extend(block)
            if self.decoder.eof:
                assert self.decoder.check == lzma.CHECK_CRC64, 'XZ must use CRC64'
                assert not self.decoder.unused_data, 'extra frame or trailing encoded bytes'
                assert not self.stream.read(1), 'trailing encoded bytes after XZ frame'
                assert self.decoded == self.expected, 'truncated decoded range payload'
                self.finished = True
        return bytes(result)

    def complete_encoding_proof(self):
        assert self.finished and self.decoder.eof and self.decoded == self.expected
        return {'encoded_bytes': self.encoded,
                'encoded_sha256': self.encoded_SHA.hexdigest(),
                'decoded_bytes': self.decoded,
                'single_XZ_frame_CRC64_and_exact_EOF_passed': True}
