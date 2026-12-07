"""Bounded partial-page disk cache, not a database or deployment entry point.

Only a fully source-SHA-verified reader may populate this cache. B-tree page
selection affects retention only: it never validates or skips SQLite checks.
Original full integrity checks and byte/row readbacks remain mandatory.
"""
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import shutil
import struct
import threading

from range_sqlite_candidate import GzipMemberPages,canonical,MAX_ARCHIVE_BYTES

PAGE=4096
HEADER=4096
RECORD=struct.Struct('>Q32s')
SLOT=RECORD.size+PAGE
MAX_DISK_BYTES=8*1024**3


class BoundedPageCache:
    def __init__(self,path,*,source_sha256,source_bytes,max_bytes,min_free_bytes=0):
        self.path=Path(path).absolute()
        if (type(max_bytes) is not int or not HEADER+SLOT<=max_bytes<=MAX_DISK_BYTES or
                type(source_bytes) is not int or not PAGE<=source_bytes<=MAX_ARCHIVE_BYTES or
                len(source_sha256)!=64 or any(x not in '0123456789abcdef' for x in source_sha256) or
                type(min_free_bytes) is not int or min_free_bytes<0):
            raise ValueError('explicit source binding and disk cap required')
        if any(x.is_symlink() for x in (self.path,*self.path.parents)):
            raise ValueError('ordinary exclusive cache path required')
        if min_free_bytes and shutil.disk_usage(self.path.parent).free<min_free_bytes+HEADER:
            raise ValueError('original free-space reserve exhausted before cache creation')
        self.min_free_bytes=min_free_bytes
        self.source_sha256=source_sha256;self.source_bytes=source_bytes;self.max_bytes=max_bytes
        self.max_slots=(max_bytes-HEADER)//SLOT
        meta=canonical({'kind':'rbf_selected_source_pages_candidate_v1','source_sha256':source_sha256,
            'source_bytes':source_bytes,'page_bytes':PAGE,'max_cache_file_bytes':max_bytes})
        self.header=(b'RBFSELECTEDPAGES1\n'+struct.pack('>I',len(meta))+meta).ljust(HEADER,b'\0')
        assert len(self.header)==HEADER
        self.fd=os.open(self.path,os.O_CREAT|os.O_EXCL|os.O_RDWR|getattr(os,'O_NOFOLLOW',0),0o600)
        self.identity=os.fstat(self.fd)
        self.index=OrderedDict();self.next_slot=0;self.hits=0;self.misses=0;self.evictions=0
        self.lock=threading.RLock();self.closed=False
        self._write(0,self.header)

    def _write(self,offset,raw):
        done=0
        while done<len(raw):
            n=os.pwrite(self.fd,raw[done:],offset+done)
            if n<=0:raise OSError('short cache write')
            done+=n

    def _check(self):
        if self.closed:raise ValueError('cache closed')
        st=os.fstat(self.fd)
        if ((st.st_dev,st.st_ino)!=(self.identity.st_dev,self.identity.st_ino) or
                not HEADER<=st.st_size<=self.max_bytes or
                os.pread(self.fd,HEADER,0)!=self.header):
            raise ValueError('owned cache file or source header changed')
        if self.min_free_bytes and shutil.disk_usage(self.path.parent).free<self.min_free_bytes:
            raise ValueError('original free-space reserve exhausted')

    def _key(self,offset):
        if type(offset) is not int or offset<0 or offset%PAGE or offset+PAGE>self.source_bytes:
            raise ValueError('complete aligned source page required')

    def _read(self,offset,slot):
        raw=os.pread(self.fd,SLOT,HEADER+slot*SLOT)
        if len(raw)!=SLOT:raise ValueError('cache record truncated')
        key,pin=RECORD.unpack(raw[:RECORD.size]);data=raw[RECORD.size:]
        if key!=offset or hashlib.sha256(data).digest()!=pin:
            raise ValueError('cached page offset or full SHA differs')
        return data

    def get(self,offset):
        with self.lock:
            self._check();self._key(offset)
            if offset not in self.index:self.misses+=1;return None
            data=self._read(offset,self.index[offset]);self.index.move_to_end(offset);self.hits+=1
            return data

    def put(self,offset,data):
        with self.lock:
            self._check();self._key(offset)
            if type(data) is not bytes or len(data)!=PAGE:raise ValueError('exact page bytes required')
            if offset in self.index:
                if self._read(offset,self.index[offset])!=data:raise ValueError('immutable source page changed')
                self.index.move_to_end(offset);return
            if self.next_slot<self.max_slots:
                if self.min_free_bytes and shutil.disk_usage(self.path.parent).free<self.min_free_bytes+2*PAGE:
                    raise ValueError('original free-space reserve exhausted before cache growth')
                slot=self.next_slot;self.next_slot+=1
            else:
                _,slot=self.index.popitem(last=False);self.evictions+=1
            raw=RECORD.pack(offset,hashlib.sha256(data).digest())+data
            self._write(HEADER+slot*SLOT,raw)
            if self._read(offset,slot)!=data:raise ValueError('cache write readback differs')
            self.index[offset]=slot
            assert os.fstat(self.fd).st_size<=self.max_bytes

    def info(self):
        with self.lock:
            self._check()
            return {'hits':self.hits,'misses':self.misses,'evictions':self.evictions,
                'pages':len(self.index),'file_bytes':os.fstat(self.fd).st_size,
                'max_file_bytes':self.max_bytes,'max_slots':self.max_slots,
                'source_sha256':self.source_sha256,'source_bytes':self.source_bytes}

    def close(self):
        if not self.closed:
            os.fsync(self.fd);os.close(self.fd);self.closed=True;self.index.clear()

    def release_owned_after_verified_use(self):
        with self.lock:
            self._check();st=self.path.stat(follow_symlinks=False)
            if self.path.is_symlink() or (st.st_dev,st.st_ino)!=(self.identity.st_dev,self.identity.st_ino):
                raise ValueError('cache path replaced; preserve it')
            self.close();self.path.unlink()


class SelectiveCachedPages(GzipMemberPages):
    def __init__(self,*args,disk_cache,**kwargs):
        super().__init__(*args,**kwargs)
        if disk_cache.source_bytes!=self.size:raise ValueError('source member size differs')
        self.disk_cache=disk_cache;self.cache_ready=False

    def verify_sha256(self,expected):
        with self.lock:
            self.cache_ready=False;self.verified=False
            if expected!=self.disk_cache.source_sha256:raise ValueError('cache source SHA binding differs')
            try:
                result=super().verify_sha256(expected)
                header=super().read_at(0,100)
                if header[:16]!=b'SQLite format 3\0' or int.from_bytes(header[16:18],'big')!=PAGE:
                    raise ValueError('candidate requires original 4096-byte SQLite pages')
            except BaseException:
                self.verified=False
                raise
            self.cache_ready=True
            return result

    def read_at(self,offset,size):
        if (type(offset) is not int or type(size) is not int or offset<0 or
                size<0 or size>self.read_limit or offset+size>self.size):
            raise ValueError('SQLite page read outside member or request limit')
        with self.lock:
            if not self.cache_ready or not self.verified or offset%PAGE or size%PAGE:
                return super().read_at(offset,size)
            parts=[]
            for position in range(offset,offset+size,PAGE):
                data=self.disk_cache.get(position)
                if data is None:
                    data=super().read_at(position,PAGE)
                    # This is a retention heuristic, never an integrity verdict.
                    flag=data[100] if position==0 else data[0]
                    if flag in (2,5,10,13):self.disk_cache.put(position,data)
                parts.append(data)
            return b''.join(parts)
