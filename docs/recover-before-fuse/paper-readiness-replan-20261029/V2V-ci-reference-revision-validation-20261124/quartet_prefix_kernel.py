"""Cursor for the frozen fresh-state oracle over its immutable SQLite database."""
from collections import OrderedDict
import json


class Observations:
    """Keep only clock/slot metadata resident. Decode full rows on demand."""

    def __init__(self, db, table):
        self.db = db
        self.table = table
        self.cache = OrderedDict()
        self.meta = {}
        for i, raw in db.execute(f'SELECT i,raw FROM {table}'):
            row = json.loads(raw)
            node = row['node']
            self.meta[i] = (row['state_us'], (node['source_id'], node['frame_id']), node, row['score'])

    def full(self, i):
        if i not in self.cache:
            raw, = self.db.execute(f'SELECT raw FROM {self.table} WHERE i=?', (i,)).fetchone()
            self.cache[i] = json.loads(raw)
            if len(self.cache) > 256:
                self.cache.popitem(last=False)
        self.cache.move_to_end(i)
        return self.cache[i]

    def __getitem__(self, i):
        return Observation(self, i)


class Observation:
    __slots__ = ('store', 'i')

    def __init__(self, store, i):
        self.store = store
        self.i = i

    def __getitem__(self, key):
        if key == 'state_us':
            return self.store.meta[self.i][0]
        if key == 'node':
            return self.store.meta[self.i][2]
        if key == 'score':
            return self.store.meta[self.i][3]
        return self.store.full(self.i)[key]


def install(oracle):
    """Keep the frozen numerical functions and output loop; cache validated path membership."""
    class CursorKernel(oracle.Kernel):
        def __init__(self, db, component):
            assert component is None or type(component) is int and component >= 0
            self.db = db
            self.prefix = '' if component is None else f'pc{component}_'
            self._prefix_records = OrderedDict()
            self._potential_membership = OrderedDict()
            self.rows = Observations(db, self.prefix+'observations')
            self.active = {}
            self.path = []
            self.labels = []
            self.by_root = {}
            self.last = {}
            self.slots = set()

        def groups(self, handle):
            # Walk to the common ancestor. All retained ancestors have already
            # passed the original depth, potential, lineage and source-frame checks.
            suffix = []
            seen = set()
            while handle and handle not in self.active:
                assert handle not in seen
                seen.add(handle)
                record = self._prefix_record(handle)
                assert record is not None and record[0] == handle
                suffix.append(record)
                handle = record[1]
            common = self.active[handle] if handle else 0
            while len(self.path) > common:
                h, previous = self.path.pop()
                del self.active[h]
                root = self.labels.pop()
                i = len(self.path)
                self.slots.remove((root, self.rows.meta[i][1]))
                members = self.by_root[root]
                members.pop()
                if members:
                    self.last[root] = previous
                else:
                    del self.last[root], self.by_root[root]
            for h, parent, depth, choice, stored_root, previous in reversed(suffix):
                i = len(self.labels)
                assert depth == i+1 and -1 <= choice < i
                root = i if choice == -1 else self.labels[choice]
                assert root == stored_root and previous == self.last.get(root)
                assert self._has_potential(i, choice)
                slot = (root, self.rows.meta[i][1])
                assert slot not in self.slots
                self.slots.add(slot)
                self.by_root.setdefault(root, []).append(self.rows[i])
                self.labels.append(root)
                self.path.append((h, previous))
                self.active[h] = depth
                self.last[root] = h
            return self.by_root, self.labels

    oracle.Kernel = CursorKernel
