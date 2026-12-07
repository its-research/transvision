"""In-memory synthetic transport profile, never a database/numerical admission."""
import gzip
import hashlib
import io
import random
import tarfile
import time

from range_sqlite_candidate import canonical, digest, VerifiedRangeFile, GzipMemberPages
from scan_range_archive_binding_candidate import scan
from indexed_archive_from_binding_candidate import indexed_from_binding
from unbuffered_indexed_archive_candidate import unbuffered_indexed_from_binding


def profile():
    # Exceed the existing64MiB read buffer without materializing any source file.
    raw = random.Random(1337).randbytes(80*1024**2)
    name = 'synthetic/transport-bytes.bin'
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w') as archive:
        member = tarfile.TarInfo(name)
        member.size = len(raw)
        archive.addfile(member, io.BytesIO(raw))
    compressed = gzip.compress(stream.getvalue(), compresslevel=1, mtime=0)
    del stream
    inventory = {'archive_bytes': len(compressed), 'archive_sha256': digest(compressed),
                 'members': 1, 'unpacked_file_bytes': len(raw),
                 'files': [{'name': name, 'bytes': len(raw), 'sha256': digest(raw)}]}
    binding = scan(io.BytesIO(compressed), inventory,
                   inventory_sha256=digest(canonical(inventory)), block_bytes=16*1024**2)
    binding.update(status='completed', scope='synthetic bytes only; no SQLite claim')
    binding_sha = digest(canonical(binding))
    window_order = [value for pair in zip(range(10), range(19, 9, -1)) for value in pair]
    trace = [(window*4*1024**2 + 16384, 4096) for window in window_order]*4
    results = {}
    for label, factory in [('native_buffered', indexed_from_binding),
                           ('native_unbuffered', unbuffered_indexed_from_binding)]:
        source = VerifiedRangeFile(lambda off, size: compressed[off:off+size], binding['block_manifest'],
            manifest_sha256=binding['block_manifest_sha256'], expected_archive_sha256=digest(compressed),
            max_cache_bytes=64*1024**2, max_read_bytes=1024**2)
        with source, factory(source, binding, binding_sha256=binding_sha) as (gz, index):
            member = binding['files'][0]
            pages = GzipMemberPages(gz, offset=member['offset'], size=len(raw),
                window_bytes=4*1024**2, max_cache_bytes=64*1024**2, max_read_bytes=1024**2)
            pages.verify_sha256(digest(raw))
            gz.seek(0)
            pages.cache.clear(); pages.cache_bytes = 0
            source.cache.clear(); source.cache_bytes = 0
            source.fetches = source.fetched_bytes = 0
            output = hashlib.sha256()
            started = time.monotonic()
            for offset, size in trace:
                actual = pages.read_at(offset, size)
                assert actual == raw[offset:offset+size]
                output.update(actual)
            results[label] = {'verified_fetches': source.fetches,
                             'verified_fetch_bytes': source.fetched_bytes,
                             'elapsed_seconds': time.monotonic()-started,
                             'trace_result_sha256': output.hexdigest(),
                             'compressed_cache_peak_bytes': source.peak_cache_bytes,
                             'decoded_page_cache_peak_bytes': pages.peak_cache_bytes,
                             'index': index}
    assert results['native_buffered']['trace_result_sha256'] == results['native_unbuffered']['trace_result_sha256']
    return {'scope': 'synthetic in-memory random byte-read profile only; no real database or scientific admission',
            'decoded_member_bytes': len(raw), 'compressed_archive_bytes': len(compressed),
            'trace_reads': len(trace), 'all_requested_bytes_exact': True, 'results': results,
            'scientific_acceptance': False, 'real_large_database_qualified': False}
