"""Unqualified 1337/0087 full-driver integration; not an executable entry.

Original input/model/cache/schedule admission and independent complete storage
qualification are mandatory caller gates. This helper neither performs nor
replaces them and grants no real-data execution authority.
"""
from contextlib import nullcontext
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

DRIVER_SHA = '7811e1b4792a55bd759756777ba48b344c9267f813c90ff57ed1b98e18867e75'
NUMERIC_SHA = '2aecc66e8c6667b8cf3dc1b6b70eda596049d9eab5cfc2a63ab29e9d5298eef5'
TRAJECTORY_SHA = '37ddf0a7437064d41f6df36a0879eb67b19a430e306c2fb1c8d6e48827c894a9'
POOL_SHA = 'ed8a8c7bcfc12c415035e94e94c0ff969f775775c6209215caa42bf415c8373d'
ADAPTER_SHA = 'f749bb85bfca927f98a6d3eb21421cf02e761797f51a52c127341a6a9728cdf8'
READER_SHA = '99e985781b8b3edaafe45ac2d310684ba5a28d057ac3d89496912796b07b23cd'
RAW_0087_SHA = '64a24631d844df9cdc192328f37a0625894be405455d053a1c5bec6c2b9c8eeb'


def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''): h.update(block)
    return h.hexdigest()


def require_source(module, expected):
    p=Path(module.__file__).absolute()
    if any(x.is_symlink() for x in (p,*p.parents)) or fingerprint(p)!=expected:
        raise ValueError('exact ordinary original source required')


def require_storage_report(path, report_sha, compact_sha):
    """Bind an already independently produced report, never run the writer.

    Caller must qualify the checker and execute its full byte/table comparison;
    verifying this small report alone is not independent storage recomputation.
    """
    p=Path(path).absolute()
    if any(x.is_symlink() for x in (p,*p.parents)) or fingerprint(p)!=report_sha:
        raise ValueError('pinned independent storage report required')
    proof=json.loads(p.read_bytes())
    if proof['source_sha256']!=RAW_0087_SHA or proof['compact_sha256']!=compact_sha:
        raise ValueError('original raw and compact physical identities must be distinct bindings')
    for key in ('all_original_witness_bytes_independently_equal',
                'all_original_nonwitness_typed_tables_independently_equal',
                'schema_and_witness_key_order_preserved','source_and_compact_files_preserved'):
        if proof.get(key) is not True:
            raise ValueError('complete independent storage coverage required')
    for key in ('producer_codec_imported','numeric_oracles_called',
                'original_database_physical_byte_identity','scientific_acceptance',
                'full_teacher_target_acceptance'):
        if proof.get(key) is not False:
            raise ValueError('storage-only independent evidence required')
    if type(proof.get('witnesses')) is not int or proof['witnesses']<=0 or not proof.get('tables'):
        raise ValueError('nonempty actual witness and typed-table coverage required')
    return proof


def verify_complete_arm(*, mode, database, compact_sha, driver, refs,
                        admission, progress, pinned_modules,
                        bind_compact_sqlite, pool_module, trajectory_adapter,
                        recording_module, reader_path, stream,
                        independent_storage_report, independent_storage_report_sha):
    """Run all six original checks in a fresh qualified arm process.

    Candidate changes only trajectory candidate execution. The caller must use
    separate fresh baseline/candidate processes and validate the output stream
    against all 15,160 original candidate results, not just the returned count.
    """
    if sys.platform!='linux' or not __debug__ or mode not in ('baseline','candidate8'):
        raise ValueError('explicit Linux original-baseline or eight-worker arm')
    require_storage_report(independent_storage_report,independent_storage_report_sha,compact_sha)
    require_source(driver,DRIVER_SHA)
    require_source(refs['trajectory'],TRAJECTORY_SHA)
    require_source(refs['trajectory'].numeric,NUMERIC_SHA)
    require_source(pool_module,POOL_SHA)
    require_source(trajectory_adapter,ADAPTER_SHA)
    if fingerprint(reader_path)!=READER_SHA:
        raise ValueError('original independent compact reader required')
    # Spawn must be able to import submitted top-level callables by their
    # ordinary module name; source-only dynamic loading does not establish it.
    if (sys.modules.get(pool_module.__name__) is not pool_module or
            importlib.import_module(pool_module.__name__) is not pool_module):
        raise ValueError('ordinary spawn-importable pool module required')
    parent=refs['trajectory'];original=parent.verify_database
    started=time.monotonic();cpu=time.process_time()
    pool_context=nullcontext(None)
    if mode=='candidate8':
        pool_context=pool_module.CandidateVerifierPool(
            parent.numeric.__file__,reader_path,READER_SHA,database,compact_sha,'0087',8)
    try:
        with pool_context as pool:
            with bind_compact_sqlite(database,compact_sha,pinned_modules) as transport:
                if mode=='candidate8':
                    observed=recording_module.RecordingPool(pool,stream)
                    # Bind only now: its copied globals must contain the scoped
                    # compact SQLite proxy, not the pre-binding sqlite3 module.
                    parent.verify_database=trajectory_adapter.bind_original(
                        parent,parent.__file__,observed)
                    recording=nullcontext()
                else:
                    recording=recording_module.record_original_numeric_calls(parent.numeric,stream)
                try:
                    with recording:
                        result=driver.verify_sequence(database,compact_sha,refs,admission,progress)
                    if transport.open_count<6:
                        raise ValueError('all six original oracle transports required')
                finally:
                    parent.verify_database=original
        if result['targets']['events']!=20 or result['targets']['labels']!=15160:
            raise ValueError('full original 1337/0087 target coverage required')
        if stream.count!=15160:
            raise ValueError('every original candidate must be recorded')
        return {'numeric':result,'mode':mode,'wall_seconds':time.monotonic()-started,
                'parent_process_CPU_seconds':time.process_time()-cpu,
                'worker_CPU_included_in_parent_process_time':False,
                'independent_input_storage_factor_or_final_collection_replaced':False,
                'full_cohort_or_paper_accepted':False}
    finally:
        parent.verify_database=original
