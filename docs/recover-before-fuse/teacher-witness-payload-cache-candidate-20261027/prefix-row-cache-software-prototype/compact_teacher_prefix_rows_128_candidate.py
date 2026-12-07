"""Separate, unqualified reader candidate with exact raw-prefix SQL caching.

The frozen base is loaded by byte SHA. Its connect and compressed-input guard
code objects are retained, with explicit private factory bindings. No existing
module, source package, live process or numerical oracle is patched.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sqlite3
import types

ROOT = Path(__file__).resolve().parent
BASE_SHA = '42353d158b1a2f50c6023c93dfa0961ed519a0ac7cdb375d2ea57bc12dacb720'
ROWS_SHA = 'c36cd1d8b8224beff88d03dd93b106b865e803aea1b49164c7170ac76fc43def'


def pinned_module(filename, digest, name):
    p = ROOT / filename
    if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError('reader dependency bytes differ: ' + filename)
    spec = importlib.util.spec_from_file_location(name, p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = pinned_module('frozen_payload_cache_reader.py', BASE_SHA, 'rbf_private_payload_reader')
rows = pinned_module('raw_prefix_rows.py', ROWS_SHA, 'rbf_private_prefix_rows')


class _SQLTransport:
    def __init__(self, connection):
        self.connection = connection

    @property
    def row_factory(self):
        return self.connection.row_factory

    @property
    def text_factory(self):
        return self.connection.text_factory

    def execute(self, sql, parameters=()):
        return sqlite3.Connection.execute(self.connection, sql, parameters)


class _PrefixReadOnly(base._ReadOnly):
    def __init__(self, database, **kwargs):
        self._prefix_rows = None
        super().__init__(database, **kwargs)
        self._prefix_rows = rows.RawPrefixRows(_SQLTransport(self), max_entries=128)

    def execute(self, sql, parameters=()):
        if self._prefix_rows is None:
            return sqlite3.Connection.execute(self, sql, parameters)
        return self._prefix_rows.execute(sql, parameters)

    def close(self):
        if self._prefix_rows is not None:
            self._prefix_rows._cache.clear()
            self._prefix_rows._bytes = 0
            self._prefix_rows._closed = True
        super().close()

    def raw_query_metrics(self):
        return dict(self._prefix_rows.metrics, accounted_cache_bytes=self._prefix_rows._bytes,
                    cache_entries=len(self._prefix_rows._cache))


def private_rebind(function, replacements):
    namespace = dict(function.__globals__)
    namespace.update(replacements)
    result = types.FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    result.__doc__ = function.__doc__
    return result


# The original globals dictionaries and public functions remain untouched.
connect = private_rebind(base.connect, {'_ReadOnly': _PrefixReadOnly})
open_compressed = contextmanager(private_rebind(base.open_compressed.__wrapped__, {'connect': connect}))
decode = base.decode
