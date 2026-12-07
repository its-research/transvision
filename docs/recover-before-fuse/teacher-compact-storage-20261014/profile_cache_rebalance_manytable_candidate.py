"""Offline many-table SQLite cache measurement; no experiment input access."""
import gzip,hashlib,io,random,sqlite3,tarfile,tempfile,time
from pathlib import Path
from range_sqlite_candidate import canonical,digest,VerifiedRangeFile,GzipMemberPages,readonly_sqlite
from scan_range_archive_binding_candidate import scan
from unbuffered_indexed_archive_candidate import unbuffered_indexed_from_binding

def run_profile():
    directory=Path(tempfile.mkdtemp(prefix='many-table-',dir='/output'));path=directory/'source.sqlite'
    rng=random.Random(1337);expected=hashlib.sha256();physical_names=[f'pc{i}_states' for i in range(240)];names=sorted(physical_names)
    with sqlite3.connect(path) as db:
        db.execute('PRAGMA journal_mode=OFF')
        for name in physical_names:
            db.execute(f'CREATE TABLE {name}(ordinal INTEGER PRIMARY KEY,payload BLOB)')
            for i in range(512):
                raw=rng.randbytes(1024);db.execute(f'INSERT INTO {name} VALUES(?,?)',(i,raw))

        db.commit();assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
        for name in names:
            for i,payload in db.execute(f'SELECT ordinal,payload FROM {name} ORDER BY rowid'):
                expected.update(canonical([name,i,digest(payload)]))
    raw=path.read_bytes();assert 120*1024**2<len(raw)<192*1024**2
    stream=io.BytesIO();member_name='synthetic/source.sqlite'
    with tarfile.open(fileobj=stream,mode='w') as archive:
        info=tarfile.TarInfo(member_name);info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
    compressed=gzip.compress(stream.getvalue(),compresslevel=1,mtime=0);del stream
    inventory={'archive_bytes':len(compressed),'archive_sha256':digest(compressed),'members':1,
      'unpacked_file_bytes':len(raw),'files':[{'name':member_name,'bytes':len(raw),'sha256':digest(raw)}]}
    binding=scan(io.BytesIO(compressed),inventory,inventory_sha256=digest(canonical(inventory)),block_bytes=16*1024**2)
    binding.update(status='completed',scope='synthetic many-table SQLite only');binding_sha=digest(canonical(binding));results=[]
    for decoded_mib,compressed_mib in [(64,64),(96,32),(96,32),(64,64)]:
        cache_kib=128
        source=VerifiedRangeFile(lambda offset,size:compressed[offset:offset+size],binding['block_manifest'],
          manifest_sha256=binding['block_manifest_sha256'],expected_archive_sha256=digest(compressed),
          max_cache_bytes=compressed_mib*1024**2,max_read_bytes=1024**2)
        with source,unbuffered_indexed_from_binding(source,binding,binding_sha256=binding_sha) as (gz,index):
            pages=GzipMemberPages(gz,offset=binding['files'][0]['offset'],size=len(raw),window_bytes=4*1024**2,
              max_cache_bytes=decoded_mib*1024**2,max_read_bytes=1024**2)
            pages.verify_sha256(digest(raw));pages.cache.clear();pages.cache_bytes=0
            source.cache.clear();source.cache_bytes=0;source.fetched_bytes=source.fetches=0
            begin=time.perf_counter()
            with readonly_sqlite(pages) as db:
                db.execute(f'PRAGMA cache_size=-{cache_kib}')
                assert list(db.execute('PRAGMA cache_size'))==[(-cache_kib,)]
                assert list(db.execute('PRAGMA query_only'))==[(1,)]
                assert list(db.execute('PRAGMA integrity_check'))==[('ok',)]
                integrity_seconds=time.perf_counter()-begin;integrity_bytes=source.fetched_bytes
                schemas=list(db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name"))
                assert [x[0] for x in schemas]==names
                h=hashlib.sha256();h2=hashlib.sha256();count=0
                for name in names:
                    assert len(list(db.execute(f'PRAGMA table_info({name})')))==2
                    for i,payload in db.execute(f'SELECT ordinal,payload FROM {name} ORDER BY rowid'):
                        h.update(canonical([name,i,digest(payload)]));count+=1
                    for i,payload in db.execute(f'SELECT ordinal,payload FROM {name} ORDER BY rowid'):
                        h2.update(canonical([name,i,digest(payload)]))
                assert count==240*512 and h.hexdigest()==h2.hexdigest()==expected.hexdigest()
                import apsw
                try:db.execute('CREATE TABLE forbidden(x)')
                except apsw.ReadOnlyError:pass
                else:raise AssertionError('source write unexpectedly allowed')
            results.append({'decoded_mib':decoded_mib,'compressed_mib':compressed_mib,'aggregate_payload_cache_cap_bytes':128*1024**2,'cache_kib':cache_kib,'integrity_seconds':integrity_seconds,
              'integrity_range_bytes':integrity_bytes,'complete_seconds':time.perf_counter()-begin,
              'complete_range_bytes':source.fetched_bytes,'range_fetches':source.fetches,
              'complete_row_digest':h.hexdigest(),'tables':len(names),'rows':count,'source_write_rejected':True,
              'decoded_cache_peak_bytes':pages.peak_cache_bytes,'compressed_cache_peak_bytes':source.peak_cache_bytes})
            print(__import__('json').dumps({'stage':'synthetic_profile_run','result':results[-1]}),flush=True)
    assert digest(path.read_bytes())==digest(raw);path.unlink();directory.rmdir()
    return {'cache_split_ABBA':True,'aggregate_payload_cache_cap_bytes':128*1024**2,'scope':'synthetic 240-table 122880-row SQLite, numeric creation and lexical read order; in-memory verified ranges, no network inference',
      'database_bytes':len(raw),'database_sha256':digest(raw),'archive_bytes':len(compressed),'results':results,
      'cold_cache_each_run':True,'ABBA_order':True,'all_rows_read_twice_and_match_fixture':True,
      'full_integrity_retained':True,'original_member_retried':False,'scientific_acceptance':False,
      'real_large_database_qualified':False}
