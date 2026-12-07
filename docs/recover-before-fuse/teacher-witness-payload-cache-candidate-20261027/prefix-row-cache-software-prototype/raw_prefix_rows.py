"""Unintegrated SQL transport prototype; never caches oracle calculations.

Wrap an already SHA-bound, immutable read-only connection. Only the three exact
raw-row SELECT shapes used by the frozen numeric oracle are eligible. A fresh
cursor position is returned on every hit. This is not a scientific admission.
"""
from collections import OrderedDict
import re
import sqlite3
import sys

SHAPES = (
    r'SELECT global_i FROM component_members WHERE component=\? ORDER BY local_i',
    r'SELECT source,frame FROM pc[0-9]+_observations WHERE i<\? ORDER BY i',
    r'SELECT i,p,w FROM pc[0-9]+_potentials WHERE i<\? ORDER BY i,p',
)


class RowsCursor:
    def __init__(self, rows, description, close_source=None):
        self._iterator = iter(rows)
        self._close_source = close_source
        self._closed = False
        self.description = description
        self.rowcount = -1
        self.lastrowid = None
        self.arraysize = 1

    def _check(self):
        if self._closed:
            raise sqlite3.ProgrammingError('Cannot operate on a closed cursor.')

    def __iter__(self):
        self._check()
        return self

    def __next__(self):
        self._check()
        return next(self._iterator)

    def fetchone(self):
        return next(self, None)

    def fetchall(self):
        self._check()
        return list(self)

    def fetchmany(self, size=None):
        self._check()
        size = self.arraysize if size is None else size
        if type(size) is not int or size < 0:
            raise ValueError('nonnegative integer fetch size required')
        from itertools import islice
        return list(islice(self, size))

    def close(self):
        self._closed = True
        if self._close_source is not None:
            self._close_source()
            self._close_source = None


class RawPrefixRows:
    def __init__(self, connection, *, max_entries=64, max_bytes=64 * 1024**2):
        if type(max_entries) is not int or max_entries < 0 or type(max_bytes) is not int or max_bytes < 0:
            raise ValueError('nonnegative integer cache bounds required')
        self.connection = connection
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._cache = OrderedDict()
        self._bytes = 0
        self.metrics = dict(hits=0, misses=0, evictions=0, bypasses=0)
        self._closed = False

    def execute(self, sql, parameters=()):
        if self._closed:
            raise sqlite3.ProgrammingError('Cannot operate on a closed database.')
        eligible = (isinstance(sql, str) and any(re.fullmatch(shape, sql) for shape in SHAPES)
                    and type(parameters) is tuple and len(parameters) == 1
                    and type(parameters[0]) is int and parameters[0] >= 0
                    and self.connection.row_factory is None and self.connection.text_factory is str
                    and self.max_entries > 0 and self.max_bytes > 0)
        if not eligible:
            self.metrics['bypasses'] += 1
            return self.connection.execute(sql, parameters)
        key = (sql, parameters)
        if key in self._cache:
            self.metrics['hits'] += 1
            self._cache.move_to_end(key)
            rows, description, _ = self._cache[key]
            return RowsCursor(rows, description)
        self.metrics['misses'] += 1
        cursor = self.connection.execute(sql, parameters)
        description = cursor.description
        rows = []
        # Conservative accounting charges each cell, including repeated objects,
        # plus tuple/list/key/dict overhead. Oversize queries stream onward using
        # the original cursor; already fetched rows are returned exactly once.
        charge = 1024 + sys.getsizeof(sql) + sys.getsizeof(parameters)
        for row in cursor:
            if type(row) is not tuple or not all(type(v) in (int, float, str, bytes, type(None)) for v in row):
                raise TypeError('raw SQLite primitive tuple rows required')
            rows.append(row)
            charge += 128 + sys.getsizeof(row) + sum(sys.getsizeof(v) for v in row)
            if charge > self.max_bytes:
                # This software prototype does not cache oversize result sets.
                # Retain lazy iteration of the remaining SQL rows.
                from itertools import chain
                return RowsCursor(chain(rows, cursor), description, cursor.close)
        rows = tuple(rows)
        cursor.close()
        while self._cache and (len(self._cache) >= self.max_entries or self._bytes + charge > self.max_bytes):
            _, (_, _, old_charge) = self._cache.popitem(last=False)
            self._bytes -= old_charge
            self.metrics['evictions'] += 1
        self._cache[key] = (rows, description, charge)
        self._bytes += charge
        return RowsCursor(rows, description)

    def close(self):
        self._cache.clear()
        self._bytes = 0
        self._closed = True
        self.connection.close()

    def __getattr__(self, name):
        return getattr(self.connection, name)
