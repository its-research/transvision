"""Reuse the sealed raw-SQL cache without its old process/thread/GPU policy."""
from pathlib import Path
import ast
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json

HERE=Path(__file__).resolve().parent
LEGACY=HERE.parent.parent/'independent-fresh-state-optimization-20261021/a100-replacement/optimized_fresh.py'
LEGACY_SHA='c1c332bc7a7c0d9b1e136a9c57a4045eff7de9048a5c4915c5b16251bb30e9f4'
ORIGINAL_SHA='46d5f6b474202961077e43f9c572f6ecfb0a98e992e9f4b19fcd37cccfce1c58'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw_cache_class():
    assert sha(LEGACY)==LEGACY_SHA
    tree=ast.parse(LEGACY.read_bytes())
    classes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('One','CachedDB')]
    assert [n.name for n in classes]==['One','CachedDB']
    # No legacy imports, initialize(), worker pool, environment settings or
    # state/output loops execute here. Reuse both classes byte-for-AST.
    namespace={'lru_cache':lru_cache,'__name__':'sealed_raw_row_cache_only'}
    exec(compile(ast.Module(body=classes,type_ignores=[]),str(LEGACY),'exec'),namespace)
    return namespace['CachedDB']


@contextmanager
def bind_original_kernel_io(module):
    """Caller runs the unmodified SHA-checking verify_database, then leaves."""
    source=Path(module.__file__)
    assert sha(source)==ORIGINAL_SHA
    # Preserve the original module's import-aware compilation context, rather
    # than comparing with an isolated class compilation. This loads definitions
    # from the exact pinned read-only oracle, without invoking its CLI.
    expected={'__name__':'frozen_kernel_code_contract','__file__':str(source)}
    exec(compile(source.read_bytes(),str(source),'exec',dont_inherit=True),expected)
    original=module.Kernel
    for name in ('__init__','groups','outputs'):
        assert getattr(original,name).__code__==getattr(expected['Kernel'],name).__code__
    CachedDB=load_raw_cache_class()
    connections={}
    class IOOnlyKernel(original):
        def __init__(self,db,component):
            key=id(db)
            if key not in connections:
                connections[key]=(db,CachedDB(db))
            assert connections[key][0] is db
            original.__init__(self,connections[key][1],component)
    assert IOOnlyKernel.groups is original.groups
    assert IOOnlyKernel.outputs is original.outputs
    proof={'original_source_SHA':ORIGINAL_SHA,'reused_cache_source_SHA':LEGACY_SHA,
           'original_groups_and_outputs_code_objects_unchanged':True,
           'cached_data':'immutable prefix rows and potential existence rows only',
           'cached_numeric_results':False,'cached_groups_or_validation_results':False,
           'parallel_worker_policy_imported':False,'environment_policy_imported':False}
    module.Kernel=IOOnlyKernel
    try:
        yield proof
    finally:
        module.Kernel=original
        proof['connection_cache_stats']=[dict(raw_SQL_queries=c.queries,**c.lookup.cache_info()._asdict())
                                         for _,c in connections.values()]
        for _,cache in connections.values():cache.lookup.cache_clear()
        proof['module_restored']=module.Kernel is original
