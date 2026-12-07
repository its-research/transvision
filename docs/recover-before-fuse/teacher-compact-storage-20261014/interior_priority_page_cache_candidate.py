"""Transport-cache retention candidate only; exact original byte checks retained.

Protect a bounded set of recently used B-tree interior pages from leaf scans.
The page-type byte is a retention hint, never an integrity verdict. All source
SHA, per-record checks, output caps, reserves and original oracles still apply.
"""
from collections import OrderedDict
from selective_sqlite_page_cache_candidate import BoundedPageCache

class _PriorityIndex(OrderedDict):
    def __init__(self,owner):
        super().__init__();self.owner=owner
    def popitem(self,last=True):
        if last:return super().popitem(last=True)
        # At most protected_limit keys may move; at least one ordinary victim
        # exists because protected_limit is strictly smaller than capacity.
        for _ in range(len(self.owner.protected)+1):
            key=next(iter(self))
            if key not in self.owner.protected:return super().popitem(last=False)
            self.move_to_end(key)
        raise AssertionError('bounded interior retention lost ordinary victim')

class InteriorPriorityPageCache(BoundedPageCache):
    def __init__(self,*args,**kwargs):
        self.protected=OrderedDict();self.protected_limit=0
        super().__init__(*args,**kwargs)
        self.protected_limit=min(4096,self.max_slots//8)
        self.index=_PriorityIndex(self)
    def _remember(self,offset,data):
        flag=data[100] if offset==0 else data[0]
        if self.protected_limit and flag in (2,5):
            self.protected[offset]=None;self.protected.move_to_end(offset)
            while len(self.protected)>self.protected_limit:self.protected.popitem(last=False)
    def get(self,offset):
        with self.lock:
            data=super().get(offset)
            if data is not None:self._remember(offset,data)
            return data
    def put(self,offset,data):
        with self.lock:
            super().put(offset,data);self._remember(offset,data)
    def info(self):
        with self.lock:
            value=super().info();value.update(protected_interior_pages=len(self.protected),
                protected_interior_limit=self.protected_limit)
            return value
    def close(self):
        super().close();self.protected.clear()
