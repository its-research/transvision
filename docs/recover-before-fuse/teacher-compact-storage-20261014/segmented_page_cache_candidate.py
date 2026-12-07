"""Transport-only cache eviction candidate with unchanged 4MiB decode reads.

Retain smaller independently evictable byte slices inside the same payload cap.
No persisted input, changed source integrity check or mathematical memoization.
"""
from range_sqlite_candidate import GzipMemberPages


class SegmentedPageCache(GzipMemberPages):
    def __init__(self,*args,segment_bytes=64*1024,**kwargs):
        super().__init__(*args,**kwargs)
        if (type(segment_bytes) is not int or not 4096<=segment_bytes<=self.window or
                self.window%segment_bytes):
            raise ValueError('bounded exact subdivision of original decode window required')
        self.decode_window_bytes=self.window
        self.segment_bytes=segment_bytes
        self.segmented=False
        self.segment_hits=0
        self.decode_prefetches=0

    def verify_sha256(self,expected):
        with self.lock:
            self.cache.clear();self.cache_bytes=0
            self.segmented=False;self.window=self.decode_window_bytes
            result=super().verify_sha256(expected)
            self.cache.clear();self.cache_bytes=0
            self.segmented=True;self.window=self.segment_bytes
            return result

    def _retain(self,index,value):
        if index in self.cache:
            return
        while self.cache and self.cache_bytes+len(value)>self.cache_limit:
            _,old=self.cache.popitem(last=False);self.cache_bytes-=len(old)
        self.cache[index]=value;self.cache_bytes+=len(value)
        self.peak_cache_bytes=max(self.peak_cache_bytes,self.cache_bytes)

    def _window(self,index):
        if not self.segmented:
            return super()._window(index)
        if index in self.cache:
            self.segment_hits+=1;self.cache.move_to_end(index)
            return self.cache[index]
        segment_start=index*self.segment_bytes
        start=segment_start//self.decode_window_bytes*self.decode_window_bytes
        length=min(self.decode_window_bytes,self.size-start)
        self.gzip.seek(self.offset+start);raw=self.gzip.read(length)
        if len(raw)!=length:
            raise ValueError('SQLite member truncated')
        self.decode_prefetches+=1
        first=start//self.segment_bytes
        wanted=None
        for offset in range(0,length,self.segment_bytes):
            key=first+offset//self.segment_bytes
            value=raw[offset:offset+self.segment_bytes]
            if key==index:
                wanted=value
            else:
                self._retain(key,value)
        assert wanted is not None
        self._retain(index,wanted)
        self.cache.move_to_end(index)
        return self.cache[index]
