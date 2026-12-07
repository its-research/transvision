"""Explicit full-index candidate for an already byte-admitted original gzip.

Only use after independently admitting the completed scanner result. That
result pins the full compressed object, every block and its decoded extent.
The original Linux1CPU/2GiB/wall limits still must be enforced externally.
Running jobs are not changed by this additional candidate entry point.
"""
from contextlib import contextmanager
import io

from range_sqlite_candidate import (VerifiedRangeFile,canonical,digest,
    MAX_ARCHIVE_BYTES,INDEX_SPACING_BYTES,INDEX_BUFFER_BYTES,
    COMPRESSED_READ_BUFFER_BYTES,MAX_INDEX_POINTS)


@contextmanager
def indexed_from_binding(source,binding,*,binding_sha256):
    if (not isinstance(source,VerifiedRangeFile) or
            digest(canonical(binding))!=binding_sha256 or
            binding.get('status')!='completed' or
            binding.get('kind')!='original_gzip_tar_range_binding_candidate_v1' or
            binding['persistent_archive_bytes']!=0 or binding['extracted_SQLite_bytes']!=0):
        raise ValueError('independently admitted complete byte-scan binding required')
    if (source.manifest!=binding['block_manifest'] or
            digest(canonical(source.manifest))!=binding['block_manifest_sha256']):
        raise ValueError('pinned compressed block map differs')
    extent=binding['decoded_archive_bytes']
    if (type(extent) is not int or not 0<extent<=MAX_ARCHIVE_BYTES or
            source.read_limit<COMPRESSED_READ_BUFFER_BYTES):
        raise ValueError('qualified decoded extent/read bound required')
    point_limit=(extent+INDEX_SPACING_BYTES-1)//INDEX_SPACING_BYTES+2
    if point_limit>MAX_INDEX_POINTS:raise ValueError('original index memory bound exceeded')
    import indexed_gzip
    source.seek(0)
    with indexed_gzip.IndexedGzipFile(fileobj=source,auto_build=False,
            spacing=INDEX_SPACING_BYTES,window_size=32768,
            readbuf_size=COMPRESSED_READ_BUFFER_BYTES,buffer_size=INDEX_BUFFER_BYTES,
            readall_buf_size=COMPRESSED_READ_BUFFER_BYTES,skip_crc_check=False) as gz:
        # The native builder inflates once to create seek dictionaries instead
        # of building lazily and replaying each buffered chunk for read output.
        # Its input/extent is already pinned by a full bounded original scan.
        gz.build_full_index()
        actual=gz.seek(0,io.SEEK_END)
        if actual!=extent or gz.raw.npoints>point_limit:
            raise ValueError('complete index decoded extent/point count differs')
        gz.seek(0)
        yield gz,{'decoded_archive_bytes':actual,'index_points':gz.raw.npoints,
            'index_spacing_bytes':INDEX_SPACING_BYTES,'decoder_buffer_bytes':INDEX_BUFFER_BYTES,
            'CRC_checks_enabled':True,'automatic_index_rebuild_disabled':True,
            'completed_scan_binding_sha256':binding_sha256,
            'whole_process_memory_qualified':False,'real_large_SQLite_qualified':False}
