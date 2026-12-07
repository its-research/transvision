"""Software candidate: immutable SQLite pages from a SHA-bound gzip archive.

Strict registered-origin range transport is provided; no extraction,
compaction or experiment admission is implemented here.
The caller supplies a bounded range fetcher and an independently pinned block
manifest from a full original compressed-byte pass. SQLite is queried through
a distinct read-only VFS; original frozen readers/SQLite modules are unchanged.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import io
import json
import threading
import uuid

MAX_ARCHIVE_BYTES=128*1024**3
MAX_BLOCK_BYTES=16*1024**2
MAX_MANIFEST_BLOCKS=131072
MAX_CACHE_BYTES=128*1024**2
INDEX_SPACING_BYTES=16*1024**2
INDEX_BUFFER_BYTES=64*1024**2
COMPRESSED_READ_BUFFER_BYTES=1024**2
MAX_INDEX_POINTS=8194


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def build_block_manifest(source, *, expected_bytes, expected_sha256, block_bytes):
    if (type(expected_bytes) is not int or type(block_bytes) is not int or
            not 0<expected_bytes<=MAX_ARCHIVE_BYTES or not 0<block_bytes<=MAX_BLOCK_BYTES or
            (expected_bytes+block_bytes-1)//block_bytes>MAX_MANIFEST_BLOCKS):
        raise ValueError('positive explicit source/block sizes required')
    if len(expected_sha256)!=64 or any(c not in '0123456789abcdef' for c in expected_sha256):
        raise ValueError('registered original archive SHA required')
    whole=hashlib.sha256();blocks=[];count=0
    while count<expected_bytes:
        wanted=min(block_bytes,expected_bytes-count)
        raw=bytearray();received=0
        while received<wanted:
            data=source.read(wanted-received)
            if not data or len(data)>wanted-received:
                raise ValueError('source truncated or oversized read')
            raw.extend(data);received+=len(data)
        whole.update(raw);blocks.append(digest(raw));count+=len(raw)
    if source.read(1) or whole.hexdigest()!=expected_sha256:
        raise ValueError('full compressed source identity differs')
    return {'bytes':count,'sha256':expected_sha256,'block_bytes':block_bytes,'blocks':blocks}


def http_range_fetcher(url,token,*,expected_bytes):
    """Strict registered-origin transport; caller still verifies block SHA."""
    import urllib.request
    from urllib.parse import urlsplit
    origin=urlsplit(url)
    if (origin.scheme!='http' or origin.netloc not in ('10.100.34.118:8081','10.100.35.118:8081')
            or origin.username or origin.password or origin.query or origin.fragment):
        raise ValueError('unapproved registered origin')
    if type(expected_bytes) is not int or not 0<expected_bytes<=MAX_ARCHIVE_BYTES:
        raise ValueError('invalid registered source size')
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kwargs):return None
    opener=urllib.request.build_opener(NoRedirect)
    def fetch(offset,length):
        if (type(offset) is not int or type(length) is not int or offset<0 or
                not 0<length<=MAX_BLOCK_BYTES or offset+length>expected_bytes):
            raise ValueError('range request exceeds contract')
        request=urllib.request.Request(url,headers={'Authorization':'Bearer '+token,
            'Accept-Encoding':'identity','Range':f'bytes={offset}-{offset+length-1}'})
        with opener.open(request,timeout=30) as response:
            if (response.status!=206 or response.headers.get('Content-Range')!=
                    f'bytes {offset}-{offset+length-1}/{expected_bytes}' or
                    response.headers.get('Content-Length')!=str(length) or
                    response.headers.get('Content-Encoding','identity')!='identity'):
                raise ValueError('range response representation differs')
            raw=response.read(length+1)
            if len(raw)!=length:raise ValueError('range response length differs')
            return raw
    return fetch


@contextmanager
def indexed_archive(source, *, max_decoded_bytes):
    """Build an index with explicit buffers and a bounded full decode pass.

    This is a software candidate, not a Linux process-memory admission.
    The outer qualified runner must still enforce its original 2GiB RAM and
    wall-time limits. No imported index or decoder options can bypass these
    settings. An original-byte scan still must pin the block manifest.
    """
    if (not isinstance(source,VerifiedRangeFile) or source.read_limit<COMPRESSED_READ_BUFFER_BYTES or
            type(max_decoded_bytes) is not int or
            not 0<max_decoded_bytes<=MAX_ARCHIVE_BYTES):
        raise ValueError('bounded verified archive source required')
    import indexed_gzip
    source.seek(0)
    # zran restarts at an index point on each underlying read. Use an explicit
    # 4*spacing BufferedReader buffer to amortize that work, while bounding the
    # index dictionaries to ~256MiB at the128GiB decoded ceiling. Those are
    # component sizes; the outer2GiB process limit remains mandatory.
    with indexed_gzip.IndexedGzipFile(fileobj=source,
            spacing=INDEX_SPACING_BYTES,window_size=32768,
            readbuf_size=COMPRESSED_READ_BUFFER_BYTES,buffer_size=INDEX_BUFFER_BYTES,
            readall_buf_size=COMPRESSED_READ_BUFFER_BYTES,skip_crc_check=False) as gz:
        decoded=0
        while True:
            block=gz.read(min(COMPRESSED_READ_BUFFER_BYTES,max_decoded_bytes-decoded+1))
            decoded+=len(block)
            if decoded>max_decoded_bytes:
                raise ValueError('decoded archive exceeds bound')
            if gz.raw.npoints>MAX_INDEX_POINTS:
                raise ValueError('gzip index point bound exceeded')
            if not block:break
        gz.seek(0)
        yield gz,{'decoded_archive_bytes':decoded,'index_points':gz.raw.npoints,
                  'index_spacing_bytes':INDEX_SPACING_BYTES,
                  'decoder_buffer_bytes':INDEX_BUFFER_BYTES,
                  'compressed_read_buffer_bytes':COMPRESSED_READ_BUFFER_BYTES,
                  'whole_process_memory_qualified':False}


class VerifiedRangeFile(io.RawIOBase):
    """Seekable compressed bytes with a bounded, independently verified LRU.

    fetch(offset,length) must return exactly that immutable range. Use the
    strict HTTP transport for registered remote sources; every block is still
    checked against a separately pinned manifest before its bytes are used.
    """
    def __init__(self,fetch,manifest,*,manifest_sha256,expected_archive_sha256,
                 max_cache_bytes,max_read_bytes):
        super().__init__()
        # IOBase may call close even when constructor validation fails.
        self.cache=OrderedDict();self.cache_bytes=0
        if digest(canonical(manifest))!=manifest_sha256 or manifest['sha256']!=expected_archive_sha256:
            raise ValueError('block manifest identity differs')
        size,block=manifest['bytes'],manifest['block_bytes']
        if (any(type(n) is not int or n<=0 for n in (size,block,max_read_bytes,max_cache_bytes))
                or size>MAX_ARCHIVE_BYTES or block>MAX_BLOCK_BYTES or max_read_bytes>MAX_BLOCK_BYTES
                or max_cache_bytes>MAX_CACHE_BYTES
                or max_cache_bytes<block or len(manifest['blocks'])>MAX_MANIFEST_BLOCKS
                or len(manifest['blocks'])!=(size+block-1)//block):
            raise ValueError('invalid explicit block/cache bounds')
        if any(len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in manifest['blocks']):
            raise ValueError('invalid block SHA')
        self.fetch,self.manifest=fetch,manifest
        self.size,self.block=size,block
        self.cache_limit,self.read_limit=max_cache_bytes,max_read_bytes
        self.position=0;self.cache=OrderedDict();self.cache_bytes=0
        self.peak_cache_bytes=0;self.fetched_bytes=0;self.fetches=0

    def readable(self):return True
    def seekable(self):return True
    def writable(self):return False
    def tell(self):return self.position

    def seek(self,offset,whence=io.SEEK_SET):
        self._checkClosed()
        if type(offset) is not int or whence not in (0,1,2):raise ValueError('invalid seek')
        position=offset+(self.position if whence==1 else self.size if whence==2 else 0)
        if position<0:raise ValueError('negative seek')
        self.position=position;return position

    def _block(self,index):
        if index in self.cache:
            self.cache.move_to_end(index);return self.cache[index]
        start=index*self.block;length=min(self.block,self.size-start)
        while self.cache and self.cache_bytes+length>self.cache_limit:
            _,old=self.cache.popitem(last=False);self.cache_bytes-=len(old)
        data=self.fetch(start,length)
        if not isinstance(data,bytes) or len(data)!=length:
            raise ValueError('range length differs')
        if digest(data)!=self.manifest['blocks'][index]:
            raise ValueError('range SHA differs')
        self.fetches+=1;self.fetched_bytes+=length
        self.cache[index]=data;self.cache_bytes+=len(data)
        self.peak_cache_bytes=max(self.peak_cache_bytes,self.cache_bytes)
        return data

    def read(self,size=-1):
        self._checkClosed()
        if type(size) is not int or size<0 or size>self.read_limit:
            raise ValueError('explicit bounded read required')
        stop=min(self.position+size,self.size);parts=[]
        while self.position<stop:
            index,within=divmod(self.position,self.block)
            data=self._block(index);count=min(len(data)-within,stop-self.position)
            parts.append(data[within:within+count]);self.position+=count
        return b''.join(parts)

    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)

    def close(self):
        self.cache.clear();self.cache_bytes=0;super().close()


class GzipMemberPages:
    """A known, separately SHA-verified tar member, never a materialized DB.

    The member's offset/size/hash must be bound by a complete archive/member
    scan. This prototype does not manufacture that provenance from an offset.
    """
    def __init__(self,gzip_file,*,offset,size,window_bytes,max_cache_bytes,max_read_bytes):
        if (any(type(n) is not int or n<=0 for n in (size,window_bytes,max_cache_bytes,max_read_bytes))
                or type(offset) is not int or offset<0
                or offset+size>MAX_ARCHIVE_BYTES
                or window_bytes>MAX_BLOCK_BYTES or max_read_bytes>MAX_BLOCK_BYTES
                or max_cache_bytes>MAX_CACHE_BYTES
                or max_cache_bytes<window_bytes):raise ValueError('invalid page-cache bounds')
        self.gzip=gzip_file;self.offset=offset;self.size=size;self.window=window_bytes
        self.cache_limit=max_cache_bytes;self.read_limit=max_read_bytes
        self.cache=OrderedDict();self.cache_bytes=0;self.peak_cache_bytes=0
        self.lock=threading.RLock()
        self.verified=False

    def verify_sha256(self,expected):
        """Read the full original member before any SQLite qualification."""
        self.verified=False
        whole=hashlib.sha256()
        for offset in range(0,self.size,self.read_limit):
            whole.update(self.read_at(offset,min(self.read_limit,self.size-offset)))
        if whole.hexdigest()!=expected:raise ValueError('full original SQLite member SHA differs')
        self.verified=True
        return whole.hexdigest()

    def _window(self,index):
        if index in self.cache:
            self.cache.move_to_end(index);return self.cache[index]
        start=index*self.window;length=min(self.window,self.size-start)
        while self.cache and self.cache_bytes+length>self.cache_limit:
            _,old=self.cache.popitem(last=False);self.cache_bytes-=len(old)
        self.gzip.seek(self.offset+start);raw=self.gzip.read(length)
        if len(raw)!=length:raise ValueError('SQLite member truncated')
        self.cache[index]=raw;self.cache_bytes+=length
        self.peak_cache_bytes=max(self.peak_cache_bytes,self.cache_bytes)
        return raw

    def read_at(self,offset,size):
        if (type(offset) is not int or type(size) is not int or offset<0
                or size<0 or size>self.read_limit or offset+size>self.size):
            raise ValueError('SQLite page read outside member or request limit')
        with self.lock:
            stop=offset+size;parts=[]
            while offset<stop:
                index,within=divmod(offset,self.window)
                raw=self._window(index);n=min(len(raw)-within,stop-offset)
                parts.append(raw[within:within+n]);offset+=n
            return b''.join(parts)


@contextmanager
def readonly_sqlite(pages):
    """Expose only MAIN_DB readonly operations; reject filesystem writes."""
    if not pages.verified:raise ValueError('full original SQLite member SHA required')
    import apsw
    class File:
        def xRead(self,amount,offset):return pages.read_at(offset,amount)
        def xFileSize(self):return pages.size
        def xSectorSize(self):return 4096
        def xDeviceCharacteristics(self):return apsw.SQLITE_IOCAP_IMMUTABLE
        def xCheckReservedLock(self):return False
        def xLock(self,level):pass
        def xUnlock(self,level):pass
        def xClose(self):pass
        def xFileControl(self,op,pointer):return False
        def xWrite(self,*args):raise apsw.ReadOnlyError('source is immutable')
        def xTruncate(self,*args):raise apsw.ReadOnlyError('source is immutable')
        def xSync(self,*args):pass
    class VFS(apsw.VFS):
        def xFullPathname(self,name):return 'sealed-source.sqlite'
        def xAccess(self,name,flags):return False
        def xDelete(self,*args):raise apsw.ReadOnlyError('source is immutable')
        def xOpen(self,name,flags):
            if (flags[0]&(apsw.SQLITE_OPEN_READWRITE|apsw.SQLITE_OPEN_CREATE)
                    or not flags[0]&apsw.SQLITE_OPEN_MAIN_DB):
                raise apsw.ReadOnlyError('only readonly main database is admitted')
            flags[1]=apsw.SQLITE_OPEN_READONLY;return File()
    name='rbf-bounded-gzip-'+uuid.uuid4().hex
    vfs=VFS(name,'');connection=None
    try:
        connection=apsw.Connection('sealed-source.sqlite',vfs=name,flags=apsw.SQLITE_OPEN_READONLY)
        connection.execute('PRAGMA query_only=ON')
        connection.execute('PRAGMA mmap_size=0')
        connection.execute('PRAGMA temp_store=MEMORY')
        connection.execute('PRAGMA cache_size=-128')
        yield connection
    finally:
        if connection is not None:connection.close()
        vfs.unregister()
