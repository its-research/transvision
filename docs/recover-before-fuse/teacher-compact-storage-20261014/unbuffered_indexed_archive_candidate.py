"""Candidate: preserve full verified index, avoid buffered random-read prefetch."""
from contextlib import contextmanager

from indexed_archive_from_binding_candidate import indexed_from_binding


@contextmanager
def unbuffered_indexed_from_binding(source, binding, *, binding_sha256):
    with indexed_from_binding(source, binding, binding_sha256=binding_sha256) as (buffered, report):
        raw = buffered.raw
        assert raw.fileobj() is source
        raw.seek(0)
        yield raw, dict(report, random_read_buffered_prefetch_bypassed=True,
                        real_large_database_qualified=False)
