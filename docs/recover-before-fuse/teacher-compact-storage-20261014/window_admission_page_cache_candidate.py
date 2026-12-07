"""Fixed window-wise retention candidate; never a source-validation shortcut.

Retain only B-tree pages offered by the original selector in windows0mod4.
This changes retention only. Every requested byte still comes from the fully
SHA-qualified source or the unchanged per-record SHA-verified cache. File,
source-binding, reserve, and exact-byte failures remain mandatory.
"""
from selective_sqlite_page_cache_candidate import BoundedPageCache,PAGE

class WindowAdmissionPageCache(BoundedPageCache):
    def __init__(self,*args,**kwargs):
        self.admission_skips=0
        super().__init__(*args,**kwargs)
    def put(self,offset,data):
        with self.lock:
            if (type(offset) is int and offset>=0 and (offset//(4*1024**2))%4!=0
                    and offset not in self.index):
                # A skipped offer still must pass the original validity checks.
                # It cannot return/use a cached byte or grow the cache file.
                self._check();self._key(offset)
                if type(data) is not bytes or len(data)!=PAGE:
                    raise ValueError('exact page bytes required')
                self.admission_skips+=1;return
            return super().put(offset,data)
    def info(self):
        with self.lock:
            value=super().info();value.update(admission_skips=self.admission_skips,
              admission_window_bytes=4*1024**2,admission_modulus=4,admission_phase=0)
            return value
