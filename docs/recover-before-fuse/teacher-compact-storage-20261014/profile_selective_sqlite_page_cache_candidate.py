"""Synthetic SQLite full-integrity/readback comparison; no real input access."""
import gzip
import hashlib
import io
from pathlib import Path
import random
import sqlite3
import tarfile
import tempfile
import time

from range_sqlite_candidate import canonical,digest,VerifiedRangeFile,GzipMemberPages,readonly_sqlite
from scan_range_archive_binding_candidate import scan
from unbuffered_indexed_archive_candidate import unbuffered_indexed_from_binding
from selective_sqlite_page_cache_candidate import BoundedPageCache,SelectiveCachedPages
from check_selective_sqlite_page_cache_candidate import run_controls


def profile():
    controls=run_controls()
    directory=Path(tempfile.mkdtemp(prefix='synthetic-sqlite-',dir='/output'))
    path=directory/'source.sqlite'
    rng=random.Random(1337)
    with sqlite3.connect(path) as db:
        db.execute('PRAGMA journal_mode=OFF')
        db.execute('CREATE TABLE priority_probe_witnesses(sha TEXT PRIMARY KEY,raw_bytes INTEGER,payload BLOB)')
        db.execute('CREATE TABLE references_fixture(ordinal INTEGER PRIMARY KEY,witness_sha TEXT)')
        for i in range(512):
            raw=rng.randbytes(256*1024)
            pin=digest(raw)
            db.execute('INSERT INTO priority_probe_witnesses VALUES(?,?,?)',(pin,len(raw),raw))
            db.execute('INSERT INTO references_fixture VALUES(?,?)',(i,pin))
        db.commit()
        assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
    raw=path.read_bytes();assert 128*1024**2<len(raw)<160*1024**2
    stream=io.BytesIO();name='synthetic/source.sqlite'
    with tarfile.open(fileobj=stream,mode='w') as archive:
        info=tarfile.TarInfo(name);info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
    compressed=gzip.compress(stream.getvalue(),compresslevel=1,mtime=0);del stream
    inventory={'archive_bytes':len(compressed),'archive_sha256':digest(compressed),
        'members':1,'unpacked_file_bytes':len(raw),'files':[{'name':name,'bytes':len(raw),'sha256':digest(raw)}]}
    binding=scan(io.BytesIO(compressed),inventory,inventory_sha256=digest(canonical(inventory)),block_bytes=16*1024**2)
    binding.update(status='completed',scope='synthetic SQLite only')
    binding_sha=digest(canonical(binding));results={}
    for label,small in [('original_4MiB',None),('selected_disk_pages',True)]:
        source=VerifiedRangeFile(lambda offset,size:compressed[offset:offset+size],binding['block_manifest'],
            manifest_sha256=binding['block_manifest_sha256'],expected_archive_sha256=digest(compressed),
            max_cache_bytes=64*1024**2,max_read_bytes=1024**2)
        with source,unbuffered_indexed_from_binding(source,binding,binding_sha256=binding_sha) as (gz,index):
            member=binding['files'][0]
            kwargs=dict(offset=member['offset'],size=len(raw),window_bytes=4*1024**2,
                max_cache_bytes=64*1024**2,max_read_bytes=1024**2)
            disk=None if small is None else BoundedPageCache(directory/'selected-pages.bin',source_sha256=digest(raw),source_bytes=len(raw),max_bytes=16*1024**2)
            pages=GzipMemberPages(gz,**kwargs) if small is None else SelectiveCachedPages(gz,disk_cache=disk,**kwargs)
            pages.verify_sha256(digest(raw));assert pages.verified
            pages.cache.clear();pages.cache_bytes=0
            source.cache.clear();source.cache_bytes=0;source.fetched_bytes=source.fetches=0
            begin=time.perf_counter()
            with readonly_sqlite(pages) as db:
                integrity=list(db.execute('PRAGMA integrity_check'))
                assert integrity==[('ok',)]
                integrity_seconds=time.perf_counter()-begin
                integrity_bytes=source.fetched_bytes
                h=hashlib.sha256();count=0
                for sha,size,payload in db.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY sha'):
                    assert len(payload)==size and digest(payload)==sha
                    h.update(canonical([sha,size,digest(payload)]));count+=1
                references=list(db.execute('SELECT ordinal,witness_sha FROM references_fixture ORDER BY ordinal'))
                h.update(canonical(references));assert count==512 and len(references)==512
            results[label]={'integrity_result':integrity,'integrity_seconds':integrity_seconds,
                'integrity_verified_range_bytes':integrity_bytes,'complete_row_digest':h.hexdigest(),
                'all_512_payload_SHA_checked':True,'complete_phase_seconds':time.perf_counter()-begin,
                'complete_phase_verified_range_bytes':source.fetched_bytes,
                'decoded_cache_peak_bytes':pages.peak_cache_bytes,'compressed_cache_peak_bytes':source.peak_cache_bytes,
                'index':index,'post_SHA_window_bytes':pages.window,'selected_disk_cache_info':disk.info() if disk else None}
            if disk is not None:disk.release_owned_after_verified_use()
    assert len({v['complete_row_digest'] for v in results.values()})==1
    # Only this successful control's freshly generated synthetic fixture.
    assert path.is_file() and not path.is_symlink() and digest(path.read_bytes())==digest(raw)
    path.unlink();directory.rmdir()
    return {'scope':'single synthetic128MiB SQLite; in-memory range fetch, not network or original70GB feasibility',
        'controls':controls,'database_bytes':len(raw),'database_sha256':digest(raw),
        'archive_bytes':len(compressed),'all_logical_rows_equal':True,'results':results,
        'own_synthetic_fixture_released_after_success':True,'original_full_integrity_check_retained':True,
        'index_and_cache_caps_unchanged':True,'original_member_retried':False,
        'scientific_acceptance':False,'real_large_database_qualified':False}
