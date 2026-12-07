"""Candidate sealing with the original gzip settings and full-byte checks."""
from pathlib import Path
import gzip
import hashlib
import shutil
from periodic_storage_eta_candidate import PeriodicStage


def sha_file(path, progress, stage):
    path = Path(path)
    h = hashlib.sha256()
    count = 0
    with PeriodicStage(stage, progress, total=path.stat().st_size, unit='bytes') as eta:
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024**2), b''):
                h.update(block)
                count += len(block)
                eta.advance(count)
    return h.hexdigest()


def seal_compressed(source, destination, expected_sha256, *, max_output_bytes,
                    min_free_bytes=5*1024**3, progress=lambda r: None):
    source, destination = Path(source).absolute(), Path(destination).absolute()
    if any(p.is_symlink() for p in (source,*source.parents,destination,*destination.parents)) or destination.exists():
        raise ValueError('ordinary source and exclusive compressed destination required')
    if max_output_bytes <= 0 or min_free_bytes < 0:
        raise ValueError('positive storage contract required')
    if sha_file(source, progress, 'seal_source_SHA_before') != expected_sha256:
        raise ValueError('compact source SHA differs')
    before = source.stat().st_size
    copied = 0
    with PeriodicStage('seal_gzip_write', progress, total=before, unit='source_bytes') as eta:
        with source.open('rb') as incoming, destination.open('xb') as out:
            with gzip.GzipFile(filename='',fileobj=out,mode='wb',compresslevel=6,mtime=0) as encoded:
                for block in iter(lambda: incoming.read(1024**2), b''):
                    if shutil.disk_usage(destination.parent).free < min_free_bytes+2*1024**2:
                        raise ValueError('compressed storage free-space reserve exhausted')
                    encoded.write(block); encoded.flush()
                    if out.tell() > max_output_bytes:
                        raise ValueError('compressed storage byte cap exceeded')
                    copied += len(block)
                    eta.advance(copied)
        if destination.stat().st_size > max_output_bytes:
            raise ValueError('compressed storage byte cap exceeded')
    h = hashlib.sha256(); n = 0
    with PeriodicStage('seal_gzip_full_readback', progress, total=before, unit='decoded_bytes') as eta:
        with gzip.open(destination, 'rb') as decoded:
            for block in iter(lambda: decoded.read(1024**2), b''):
                n += len(block)
                if n > before:
                    raise ValueError('expanded compact database too large')
                h.update(block)
                eta.advance(n)
        if n != before or h.hexdigest() != expected_sha256:
            raise ValueError('compressed database full-byte readback differs')
    if sha_file(source, progress, 'seal_source_SHA_after') != expected_sha256:
        raise ValueError('compressed database full-byte readback differs')
    return dict(encoding='gzip', decoded_bytes=n, decoded_sha256=h.hexdigest(),
                stored_bytes=destination.stat().st_size,
                stored_sha256=sha_file(destination, progress, 'seal_output_SHA'))
