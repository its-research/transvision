"""Offline many-table SQLite cache measurement; no experiment input access."""
import gzip,hashlib,io,random,sqlite3,tarfile,tempfile,time
from pathlib import Path
from range_sqlite_candidate import canonical,digest,VerifiedRangeFile,GzipMemberPages,readonly_sqlite
from collections import Counter
from selective_sqlite_page_cache_candidate import BoundedPageCache,SelectiveCachedPages
from window_admission_page_cache_candidate import WindowAdmissionPageCache
from sequential_sha_pages_candidate import SequentialSHASelectivePages

class TimedDisk(BoundedPageCache):
    def __init__(self,*args,**kwargs):
        self.meter={k:0 for k in ('check_calls','check_seconds','get_calls','get_seconds','put_calls','put_seconds')}
        super().__init__(*args,**kwargs)
    def _check(self):
        begin=time.perf_counter()
        try:return super()._check()
        finally:self.meter['check_calls']+=1;self.meter['check_seconds']+=time.perf_counter()-begin
    def get(self,*args):
        begin=time.perf_counter()
        try:return super().get(*args)
        finally:self.meter['get_calls']+=1;self.meter['get_seconds']+=time.perf_counter()-begin
    def put(self,*args):
        begin=time.perf_counter()
        try:return super().put(*args)
        finally:self.meter['put_calls']+=1;self.meter['put_seconds']+=time.perf_counter()-begin


class TimedPriorityDisk(TimedDisk,WindowAdmissionPageCache):
    pass

class TracedPages(GzipMemberPages):
    def reset_trace(self):
        self.read_calls=0;self.requested_bytes=0;self.window_hits=0;self.window_misses=0;self.miss_seconds=0.;self.miss_windows=Counter()
    def read_at(self,offset,size):
        self.read_calls+=1;self.requested_bytes+=size
        return super().read_at(offset,size)
    def _window(self,index):
        if index in self.cache:self.window_hits+=1
        else:
            self.window_misses+=1;self.miss_windows[index]+=1
            begin=time.perf_counter();result=super()._window(index);self.miss_seconds+=time.perf_counter()-begin
            return result
        return super()._window(index)
    def trace(self):
        return {'read_calls':self.read_calls,'requested_bytes':self.requested_bytes,'window_hits':self.window_hits,'window_misses':self.window_misses,'window_miss_seconds':self.miss_seconds,'distinct_missed_windows':len(self.miss_windows),'top_missed_windows':self.miss_windows.most_common(8)}
class TracedSelectedPages(TracedPages,SelectiveCachedPages):
    pass
class TracedClusteredPages(TracedPages,SequentialSHASelectivePages):
    pass
from scan_range_archive_binding_candidate import scan
from unbuffered_indexed_archive_candidate import unbuffered_indexed_from_binding

def run_profile():
    directory=Path(tempfile.mkdtemp(prefix='many-table-',dir='/output'));path=directory/'source.sqlite'
    rng=random.Random(1337);expected=hashlib.sha256();physical_names=[f'pc{i}_states' for i in range(32)];names=sorted(physical_names)
    with sqlite3.connect(path) as db:
        db.execute('PRAGMA journal_mode=OFF')
        for name in physical_names:
            db.execute(f'CREATE TABLE {name}(ordinal INTEGER PRIMARY KEY,tag TEXT,payload BLOB)')
            for i in range(384):
                raw=rng.randbytes(8192);tag=digest(raw)[:32];db.execute(f'INSERT INTO {name} VALUES(?,?,?)',(i,tag,raw))

            db.execute(f'CREATE INDEX {name}_tag ON {name}(tag)')
        db.commit();assert db.execute('PRAGMA integrity_check').fetchall()==[('ok',)]
        for name in names:
            for i,tag,payload in db.execute(f'SELECT ordinal,tag,payload FROM {name} ORDER BY rowid'):
                expected.update(canonical([name,i,tag,digest(payload)]))
    raw=path.read_bytes();assert 96*1024**2<len(raw)<192*1024**2
    stream=io.BytesIO();member_name='synthetic/source.sqlite'
    with tarfile.open(fileobj=stream,mode='w') as archive:
        info=tarfile.TarInfo(member_name);info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
    compressed=gzip.compress(stream.getvalue(),compresslevel=1,mtime=0);del stream
    inventory={'archive_bytes':len(compressed),'archive_sha256':digest(compressed),'members':1,
      'unpacked_file_bytes':len(raw),'files':[{'name':member_name,'bytes':len(raw),'sha256':digest(raw)}]}
    binding=scan(io.BytesIO(compressed),inventory,inventory_sha256=digest(canonical(inventory)),block_bytes=16*1024**2)
    binding.update(status='completed',scope='synthetic many-table SQLite only');binding_sha=digest(canonical(binding));results=[]
    for priority in [False,True,True,False]:
        selected=True
        cache_kib=128
        delay={'active':False,'sleep_seconds':0.,'calls':0}
        def fetch(offset,size):
            if delay['active']:
                seconds=size/(100*1024**2)+.002;delay['sleep_seconds']+=seconds;delay['calls']+=1;time.sleep(seconds)
            return compressed[offset:offset+size]
        source=VerifiedRangeFile(fetch,binding['block_manifest'],
          manifest_sha256=binding['block_manifest_sha256'],expected_archive_sha256=digest(compressed),
          max_cache_bytes=64*1024**2,max_read_bytes=1024**2)
        with source,unbuffered_indexed_from_binding(source,binding,binding_sha256=binding_sha) as (gz,index):
            disk=(TimedPriorityDisk if priority else TimedDisk)(directory/'selected-pages.bin',source_sha256=digest(raw),source_bytes=len(raw),max_bytes=2*1024**2,min_free_bytes=8*1024**3) if selected else None
            kwargs=dict(offset=binding['files'][0]['offset'],size=len(raw),window_bytes=4*1024**2,
              max_cache_bytes=64*1024**2,max_read_bytes=1024**2)
            pages=(TracedClusteredPages if priority else TracedSelectedPages)(gz,disk_cache=disk,**kwargs) if selected else TracedPages(gz,**kwargs)
            disk_info=None;disk_timing=None
            source.cache.clear();source.cache_bytes=0;source.fetched_bytes=source.fetches=0
            pages.reset_trace();sha_begin=time.perf_counter();pages.verify_sha256(digest(raw))
            sha_seconds=time.perf_counter()-sha_begin;sha_range_bytes=source.fetched_bytes
            pages.cache.clear();pages.cache_bytes=0
            source.cache.clear();source.cache_bytes=0;source.fetched_bytes=source.fetches=0
            pages.reset_trace();delay['active']=True
            begin=time.perf_counter()
            with readonly_sqlite(pages) as db:
                db.execute(f'PRAGMA cache_size=-{cache_kib}')
                assert list(db.execute('PRAGMA cache_size'))==[(-cache_kib,)]
                assert list(db.execute('PRAGMA query_only'))==[(1,)]
                assert list(db.execute('PRAGMA integrity_check'))==[('ok',)]
                integrity_seconds=time.perf_counter()-begin;integrity_bytes=source.fetched_bytes;integrity_trace=pages.trace()
                schemas=list(db.execute("SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name"))
                assert [x[0] for x in schemas]==names
                if disk is not None:
                    disk_info=disk.info();disk_timing=dict(disk.meter);pages.cache_ready=False
                    disk.release_owned_after_verified_use();assert not disk.path.exists()
                h=hashlib.sha256();h2=hashlib.sha256();count=0
                for name in names:
                    assert len(list(db.execute(f'PRAGMA table_info({name})')))==3
                    for i,tag,payload in db.execute(f'SELECT ordinal,tag,payload FROM {name} ORDER BY rowid'):
                        h.update(canonical([name,i,tag,digest(payload)]));count+=1
                    for i,tag,payload in db.execute(f'SELECT ordinal,tag,payload FROM {name} ORDER BY rowid'):
                        h2.update(canonical([name,i,tag,digest(payload)]))
                assert count==32*384 and h.hexdigest()==h2.hexdigest()==expected.hexdigest()
                import apsw
                try:db.execute('CREATE TABLE forbidden(x)')
                except apsw.ReadOnlyError:pass
                else:raise AssertionError('source write unexpectedly allowed')
            results.append({'modeled_transfer':dict(delay,bytes_per_second=100*1024**2,request_delay_seconds=.002),'clustered_SHA':priority,'SHA_seconds':sha_seconds,'SHA_range_bytes':sha_range_bytes,'window_admission':priority,'selected_disk_cache':selected,'selected_cache_info':disk_info,'selected_cache_inclusive_timings':disk_timing,'cache_released_before_row_passes':True,'cache_kib':cache_kib,'integrity_seconds':integrity_seconds,
              'integrity_range_bytes':integrity_bytes,'complete_seconds':time.perf_counter()-begin,
              'complete_range_bytes':source.fetched_bytes,'range_fetches':source.fetches,
              'complete_row_digest':h.hexdigest(),'tables':len(names),'rows':count,'integrity_trace':integrity_trace,'complete_trace':pages.trace(),'source_write_rejected':True,
              'decoded_cache_peak_bytes':pages.peak_cache_bytes,'compressed_cache_peak_bytes':source.peak_cache_bytes})
            print(__import__('json').dumps({'stage':'synthetic_profile_run','result':results[-1]}),flush=True)
    assert digest(path.read_bytes())==digest(raw);path.unlink();directory.rmdir()
    return {'scope':'synthetic 32 indexed tables 12288 rows of 8KiB random blobs, numeric creation and lexical read order; 2MiB pressure-limited selected disk-cache; lifetime matches source integrity/schema phase only; inclusive filesystem timers; no network inference',
      'database_bytes':len(raw),'database_sha256':digest(raw),'archive_bytes':len(compressed),'results':results,
      'cold_cache_each_run':True,'ABBA_order':True,'all_rows_read_twice_and_match_fixture':True,
      'full_integrity_retained':True,'original_member_retried':False,'scientific_acceptance':False,
      'real_large_database_qualified':False}
