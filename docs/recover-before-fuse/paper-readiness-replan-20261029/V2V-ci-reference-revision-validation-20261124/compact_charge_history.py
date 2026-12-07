"""Replay the frozen charge requests from a compact index of an immutable component."""
from array import array
from bisect import bisect_left
import sqlite3
from functools import lru_cache
import hashlib

from replay_activation_charges import ComponentHistory


class HistoryRow:
    __slots__ = ('previous', 'order', '_component', '_index')

    def __init__(self, previous, component, index):
        self.previous = previous
        self.order = component.orders[index]
        self._component = component
        self._index = index

    @property
    def raw(self):
        return self._component.symbol(self._index)


class ScalarGate:
    """Expose exactly one root to the original production selector."""
    root = 0
    parent_handle = None
    query = ('WITH RECURSIVE chain(h) AS (SELECT ? UNION ALL SELECT p.previous_root '
             'FROM prefixes p JOIN chain c ON p.h=c.h WHERE p.previous_root IS NOT NULL) '
             'SELECT o.score,o.state_us FROM chain c JOIN prefixes p ON p.h=c.h '
             'JOIN observations o ON o.i=p.depth-1')

    def __init__(self, component):
        self.component = component
        self.config = component.config
        self.db = self

    def _prefix(self, handle):
        return self

    def execute(self, statement, args):
        if ' '.join(statement.split()) != self.query or len(args) != 1:
            raise ValueError('Unrecognized frozen score query')
        return self.component.scalar_history(args[0])


class ArchiveLookup:
    """Index an unindexed archive in an automatically removed private SQLite file."""
    def __init__(self, db, tables):
        self.archive = db
        self.tables = tables
        self.local = None
        self.expiry_query = f'SELECT max(state_us) FROM {tables}observations WHERE i<?'
        self.sha_query = f'SELECT sha FROM {tables}prefixes WHERE h=?'
        self.raw_query = f'SELECT raw FROM {tables}observations WHERE i=?'
        self.indexed = set()
        for table,key,fields,query in [('prefixes','h','parent,root,previous_root,depth,sha',self.sha_query),
                                       ('observations','i','raw',self.raw_query)]:
            query_plan = self.archive.execute('EXPLAIN QUERY PLAN '+query,(1,))
            if not any('SEARCH ' in row[3] for row in query_plan):
                if self.local is None:
                    self.local = sqlite3.connect('')
                    self.local.execute('PRAGMA cache_size=-2048')
                name = tables+table
                self.local.execute(f'CREATE TABLE {name}({key} INTEGER PRIMARY KEY,{fields})')
                columns = key+','+fields
                values = ','.join('?' for _ in columns.split(','))
                self.local.executemany(f'INSERT INTO {name} VALUES({values})',
                                       db.execute(f'SELECT {columns} FROM {name}'))
                self.indexed.add(table)
        if self.local is not None:
            self.local.commit()

    def execute(self,query,args):
        if query == self.expiry_query:
            index = bisect_left(self.indices,args[0])
            maximum = self.maxima[index-1] if index else None
            return OneResult((maximum,))
        table = 'observations' if query==self.raw_query else 'prefixes'
        return (self.local if table in self.indexed else self.archive).execute(query,args)

    def close(self):
        if self.local is not None:
            self.local.close()


class OneResult:
    def __init__(self,row):
        self.row = row

    def fetchone(self):
        return self.row


class CompactHistory(ComponentHistory):
    page_size = 512

    def __init__(self, db, component, config, steps):
        super().__init__(db, component, config)
        self.steps = steps
        self.orders = {}
        self.scores = {}
        for index,stamp,source,name,score in db.execute(
                f'SELECT i,state_us,source,node_id,score FROM {self.tables}observations'):
            self.orders[index] = (stamp,source,name)
            self.scores[index] = score
        self.connection = ArchiveLookup(db,self.tables)
        self.connection.indices = sorted(self.orders)
        maximum = None
        self.connection.maxima = []
        for i in self.connection.indices:
            stamp = self.orders[i][0]
            maximum = stamp if maximum is None else max(maximum,stamp)
            self.connection.maxima.append(maximum)
        self.page = lru_cache(maxsize=64)(self.read_page)
        self.symbols = {}
        self.equivalent = {}
        self.path = []
        self.depths = {}
        self.latest = {}
        self.pending = set()
        self.gate = ScalarGate(self)
        self.selected = lru_cache(maxsize=4096)(self.select_single)
        self.work.lookup = self.observation

    def read_page(self, number):
        start = number*self.page_size
        page = array('q', [-1]) * (4*self.page_size)
        sql = f'SELECT h,parent,root,previous_root,depth FROM {self.tables}prefixes WHERE h>=? AND h<?'
        for h,parent,root,prev,depth in self.connection.execute(sql,(start,start+self.page_size)):
            if h == 0:
                continue  # The frozen forest keeps a sentinel with NULL root at handle zero.
            offset = (h-start)*4
            page[offset] = parent or 0
            page[offset+1] = root
            page[offset+2] = -1 if prev is None else prev
            page[offset+3] = depth-1
        return page

    def link(self, h):
        self.steps.visit('prefix_visits')
        number,index = divmod(h,self.page_size)
        page = self.page(number)
        offset = 4*index
        if h < 1 or page[offset] < 0:
            raise ValueError(f'Missing prefix {h}')
        return page[offset],page[offset+1],page[offset+2],page[offset+3]

    def observation(self,h):
        _,_,prev,i = self.link(h)
        return HistoryRow(None if prev == -1 else prev,self,i)

    def raw(self,i):
        value, = self.connection.execute(f'SELECT raw FROM {self.tables}observations WHERE i=?',(i,)).fetchone()
        return value

    def symbol(self,i):
        # Intern only the raw observations needed for a late, cached replay.
        # The exact SQL value decides identity, including on a digest collision.
        if i not in self.symbols:
            value = self.raw(i)
            binary = value.encode() if isinstance(value,str) else value
            key = type(value),hashlib.sha256(binary).digest()
            candidates = self.equivalent.setdefault(key,[])
            for j in candidates:
                if self.raw(j) == value:
                    self.symbols[i] = j
                    break
            else:
                candidates.append(i)
                self.symbols[i] = i
        return self.symbols[i]

    def scalar_history(self,h):
        _,_,_,last = self.link(h)
        while h != -1:
            _,_,prev,i = self.link(h)
            if i > last:
                raise ValueError('Invalid previous-root depth')
            yield self.scores[i],self.orders[i][0]
            last = i-1
            h = prev

    def move(self,h):
        suffix = []
        while h and h not in self.depths:
            parent,root,prev,i = self.link(h)
            if suffix and i >= suffix[-1][3]:
                raise ValueError('Cycle or invalid parent depth')
            suffix.append((h,root,prev,i))
            h = parent
        depth = self.depths.get(h,0)
        while len(self.path)>depth:
            old,root,prev = self.path.pop()
            del self.depths[old]
            self.pending.discard(root)
            if prev == -1:
                del self.latest[root]
            else:
                self.latest[root] = prev
                if prev not in self.work.last_order:
                    self.pending.add(root)
        for node,root,prev,i in reversed(suffix):
            prior = self.latest.get(root,-1)
            self.latest[root] = node
            self.path.append((node,root,prior))
            self.depths[node] = len(self.path)
            if node in self.work.last_order:
                self.pending.discard(root)
            else:
                self.pending.add(root)

    def select_single(self,selector,h,stamp,filters):
        selected = tuple(selector(self.gate,h,stamp))
        if selected not in ((),(h,)):
            raise ValueError('Frozen selector returned an unrelated root')
        return bool(selected)

    def roots(self,h,stamp,selector,*,include_materialized=False):
        self.move(h)
        c = self.config.state
        filters = (c.survival_per_second,c.birth_score,c.prune_score,c.max_age_us)
        for root in sorted(self.latest if include_materialized else self.pending):
            node = self.latest[root]
            if self.selected(selector,node,stamp,filters):
                if not include_materialized:
                    self.steps.visit('materializations')
                yield node
            if not include_materialized and node in self.work.last_order:
                # ActivationCharges.materialize is a no-op for an existing state.
                self.pending.discard(root)

    def check_activation(self,stamp,row,select,cached):
        super().check_activation(stamp,row,lambda component,h,t:self.roots(h,t,select),cached)

    def release(self):
        self.connection.close()
        self.page.cache_clear()
        self.selected.cache_clear()
        # Break bound method references so the next component can reclaim memory immediately.
        self.work.lookup = None
        self.gate.component = None
        del self.page,self.selected
