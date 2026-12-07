"""Candidate: enlarge only sequential full-SHA windows, then restore original reads.

No production entry point or real-input retry is provided. Full source SHA,
SQLite integrity, selected-cache lifecycle, and independent row oracles remain
mandatory. The outer original1CPU/2GiB/4-hour admission is unchanged.
"""
from range_sqlite_candidate import GzipMemberPages
from selective_sqlite_page_cache_candidate import SelectiveCachedPages

MiB=1024**2

class _SequentialSHA:
    def __init__(self,*args,**kwargs):
        if (kwargs.get('window_bytes')!=4*MiB or kwargs.get('max_cache_bytes')!=64*MiB
                or kwargs.get('max_read_bytes')!=MiB):
            raise ValueError('original4MiB/64MiB/1MiB read contract required')
        super().__init__(*args,**kwargs)

    def verify_sha256(self,expected):
        with self.lock:
            if self.window!=4*MiB:
                raise ValueError('original SQLite window must be restored before SHA')
            self.cache.clear();self.cache_bytes=0;self.window=16*MiB
            try:
                return super().verify_sha256(expected)
            except BaseException:
                self.verified=False
                if hasattr(self,'cache_ready'):self.cache_ready=False
                raise
            finally:
                # Keys are window ordinals. They cannot survive a size change.
                self.cache.clear();self.cache_bytes=0;self.window=4*MiB

class SequentialSHAPages(_SequentialSHA,GzipMemberPages):
    pass

class SequentialSHASelectivePages(_SequentialSHA,SelectiveCachedPages):
    pass
