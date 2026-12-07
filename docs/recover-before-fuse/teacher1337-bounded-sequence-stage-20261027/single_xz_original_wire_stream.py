"""Single CRC64 XZ frame around the unchanged, self-delimiting member wire."""
import hashlib
import lzma
from original_source_member_wire import _write_all


class SingleXZWriter:
    def __init__(self, stream):
        self.stream = stream
        self.encoder = lzma.LZMACompressor(format=lzma.FORMAT_XZ,
                                         check=lzma.CHECK_CRC64, preset=6)
        self.encoded = 0
        self.decoded = 0
        self.h = hashlib.sha256()
        self.finished = False

    def emit(self, raw):
        if raw:
            _write_all(self.stream, raw)
            self.h.update(raw)
            self.encoded += len(raw)

    def write(self, raw):
        assert not self.finished
        assert len(raw) <= 1024**2
        self.emit(self.encoder.compress(raw))
        self.decoded += len(raw)
        return len(raw)

    def flush(self):
        assert not self.finished, 'single XZ finalization required'
        self.emit(self.encoder.flush())
        self.stream.flush()
        self.finished = True

    def proof(self):
        assert self.finished
        return {'encoded_bytes':self.encoded,'encoded_sha256':self.h.hexdigest(),
                'decoded_wire_bytes':self.decoded,'single_XZ_CRC64_exact_EOF':True}


class BoundedSingleXZReader:
    """Wire determines its exact end; reject any extra decoded or encoded data."""
    def __init__(self, stream, maximum_decoded_bytes):
        assert type(maximum_decoded_bytes) is int and maximum_decoded_bytes >= 0
        self.stream = stream
        self.maximum = maximum_decoded_bytes
        self.decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
        self.encoded = 0
        self.decoded = 0
        self.h = hashlib.sha256()
        self.finished = False

    def read(self, count):
        assert type(count) is int and 0 <= count <= 1024**2
        if count == 0:
            return b''
        result = bytearray()
        while len(result) < count and not self.finished:
            if self.decoder.needs_input:
                raw = self.stream.read(64*1024)
                assert raw, 'truncated single XZ wire'
                self.h.update(raw)
                self.encoded += len(raw)
            else:
                raw = b''
            limit = min(count-len(result), self.maximum-self.decoded+1)
            assert limit > 0, 'decoded wire exceeds original member bound'
            block = self.decoder.decompress(raw, max_length=limit)
            self.decoded += len(block)
            assert self.decoded <= self.maximum, 'extra decoded wire bytes'
            result.extend(block)
            if self.decoder.eof:
                assert self.decoder.check == lzma.CHECK_CRC64
                assert not self.decoder.unused_data, 'extra XZ frame or encoded tail'
                assert not self.stream.read(1), 'encoded bytes after single frame'
                self.finished = True
        return bytes(result)

    def proof(self):
        assert self.finished and self.decoder.eof
        return {'encoded_bytes':self.encoded,'encoded_sha256':self.h.hexdigest(),
                'decoded_wire_bytes':self.decoded,'single_XZ_CRC64_exact_EOF':True}
