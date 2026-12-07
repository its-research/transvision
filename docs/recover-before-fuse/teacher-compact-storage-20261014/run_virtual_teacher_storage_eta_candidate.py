"""Full real-member storage qualification candidate, without raw extraction.

No final-model references or numerical teacher-target oracles are used here.
Caller must admit the complete scanner result and original producer identity,
Linux1CPU/2GiB/zero-swap/CUDA-off runtime and separately admitted conditional wall-time contract first.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
from contextlib import closing, ExitStack

from range_sqlite_candidate import (canonical,digest,VerifiedRangeFile,
    GzipMemberPages)
from unbuffered_indexed_archive_candidate import unbuffered_indexed_from_binding
from compact_verified_pages_eta_candidate import compact_pages,original
from sha_eta_pages_candidate import SHAETAObserver
from periodic_storage_eta_candidate import PeriodicStage
from seal_storage_eta_candidate import seal_compressed, sha_file as observed_sha_file
from window_admission_page_cache_candidate import WindowAdmissionPageCache as BoundedPageCache
from sequential_sha_pages_candidate import SequentialSHASelectivePages as SelectiveCachedPages

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools/event_track_v2x'))
from compact_teacher_reader import decode
from verify_compact_teacher_collection import table_digest


def durable_json(path,value):
    raw=json.dumps(value,indent=2).encode()
    if len(raw)>1024**2:raise ValueError('metadata byte limit exceeded')
    with path.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
    directory=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(directory)
    finally:os.close(directory)
    return digest(raw)


def qualify(binding,*,binding_sha256,expected_task_id,expected_archive_sha256,
            expected_scan_source_pins,member_name,fetch,destination,
            max_compact_bytes,min_free_bytes=8*1024**3,progress=lambda r:None):
    if (digest(canonical(binding))!=binding_sha256 or binding.get('status')!='completed' or
            binding['task_id']!=expected_task_id or
            binding['block_manifest']['sha256']!=expected_archive_sha256 or
            binding['source_pins']!=expected_scan_source_pins):
        raise ValueError('completed original scanner/producer binding differs')
    if (type(max_compact_bytes) is not int or not 4096<=max_compact_bytes<=8*1024**3 or
            type(min_free_bytes) is not int or min_free_bytes<8*1024**3):
        raise ValueError('original compact storage/free-space limits required')
    if binding['persistent_archive_bytes']!=0 or binding['extracted_SQLite_bytes']!=0:
        raise ValueError('no-extraction scanner evidence required')
    manifest=binding['block_manifest']
    if digest(canonical(manifest))!=binding['block_manifest_sha256']:
        raise ValueError('compressed block map differs')
    members=[m for m in binding['files'] if m['name']==member_name]
    if len(members)!=1:raise ValueError('exact original member required')
    member=members[0];destination=Path(destination).absolute()
    if (any(p.is_symlink() for p in (destination,*destination.parents)) or destination.exists()):
        raise ValueError('exclusive ordinary output directory required')
    # Same raw compact plus compressed compact reservation used by the old
    # collector; original raw SQLite/archive reserve is unnecessary here.
    if shutil.disk_usage(destination.parent).free<2*max_compact_bytes+min_free_bytes:
        raise ValueError('both compact representations and reserve must fit')
    destination.mkdir();raw_path=destination/'compact.sqlite'
    transported=0
    def counted_fetch(offset,length):
        nonlocal transported
        data=fetch(offset,length);before=transported;transported+=len(data)
        if transported//(1024**3)>before//(1024**3):
            progress({'stage':'range_transport_activity','bytes_received':transported,
                      'acceptance_proven':False})
        return data
    source=VerifiedRangeFile(counted_fetch,manifest,
        manifest_sha256=binding['block_manifest_sha256'],
        expected_archive_sha256=expected_archive_sha256,
        max_cache_bytes=64*1024**2,max_read_bytes=1024**2)
    progress({'stage':'original_gzip_index_begin','decoded_archive_bytes':binding['decoded_archive_bytes']})
    with source, ExitStack() as index_stack:
        with PeriodicStage('original_gzip_index', progress):
            gz,index = index_stack.enter_context(unbuffered_indexed_from_binding(
                source,binding,binding_sha256=binding_sha256))
        if index['decoded_archive_bytes']!=binding['decoded_archive_bytes']:
            raise ValueError('full decoded archive extent differs')
        progress(dict(index,stage='original_gzip_index_complete'))
        cache_path=destination/'selected-source-pages.cache'
        cache_cap=min(1024**3,max_compact_bytes)
        selected_cache=BoundedPageCache(cache_path,source_sha256=member['sha256'],
            source_bytes=member['bytes'],max_bytes=cache_cap,min_free_bytes=min_free_bytes)
        try:
            class TrackedPages(SHAETAObserver,SelectiveCachedPages):
                eta_emit = staticmethod(progress)
                def verify_sha256(self,expected):
                    progress({'stage':'original_member_full_SHA_begin','bytes':self.size})
                    result=super().verify_sha256(expected)
                    progress({'stage':'original_member_full_SHA_complete','sha256':result})
                    return result
            pages=TrackedPages(gz,offset=member['offset'],size=member['bytes'],
                window_bytes=4*1024**2,max_cache_bytes=64*1024**2,max_read_bytes=1024**2,disk_cache=selected_cache)
            selected_info=None
            def release_before_destination_create():
                nonlocal selected_info
                with pages.lock:
                    pages.cache_ready=False
                    selected_info=selected_cache.info()
                    durable_json(destination/'selected-source-cache.json',{
                        'source_cache':selected_info,'source_full_integrity_and_schema_checks_completed':True,
                        'cache_ready_for_owned_scratch_release':True,'scientific_acceptance':False})
                    selected_cache.release_owned_after_verified_use()
                    progress({'stage':'selected_source_cache_released_before_compact','bytes':selected_info['file_bytes']})
            compact=compact_pages(pages,raw_path,binding,binding_sha256=binding_sha256,
                member_name=member_name,max_output_bytes=max_compact_bytes,
                min_free_bytes=min_free_bytes,progress=progress,
                before_destination_create=release_before_destination_create)
            assert selected_info is not None and selected_cache.closed and not cache_path.exists()
            metrics={'compressed_cache_peak_bytes':source.peak_cache_bytes,
                     'decoded_page_cache_peak_bytes':pages.peak_cache_bytes,
                     'verified_range_fetches':source.fetches,
                     'verified_range_bytes':source.fetched_bytes,'index':index}
            metrics['selected_source_page_cache']=selected_info
            metrics['selected_cache_released_before_seal']=True
            metrics['aggregate_output_file_cap_bytes']=2*max_compact_bytes
            metrics['source_phase_file_cap_bytes']=cache_cap
            metrics['cache_released_before_any_compact_creation']=True
            metrics['compaction_with_rollback_journal_cap_bytes']=2*max_compact_bytes
            progress({'stage':'selected_source_cache_released','bytes':selected_info['file_bytes']})
        except BaseException:
            selected_cache.close()
            raise
    # Independent decoder and typed-row hashes, with no producer codec calls.
    tables={};witnesses=0
    with closing(sqlite3.connect(raw_path.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        names={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        if names-{'priority_probe_witnesses','priority_witness_chunks'}!=set(compact['tables']):
            raise ValueError('independent table coverage differs')
        for name,expected in compact['tables'].items():
            with PeriodicStage('independent_table_digest:'+name, progress):
                tables[name]=table_digest(db,name)
            if tables[name]!=expected:raise ValueError('independent typed table differs: '+name)
        with PeriodicStage('independent_compact_witnesses', progress,
                           total=compact['witnesses'], unit='witnesses') as witness_eta:
            for key,size in db.execute('SELECT sha,raw_bytes FROM priority_probe_witnesses'):
                raw=decode(db,key)
                if len(raw)!=size or digest(raw)!=key:raise ValueError('independent original witness differs')
                witnesses+=1
                witness_eta.advance(witnesses)
                if witnesses%500==0:progress({'stage':'independent_compact_witnesses','rows':witnesses})
    if witnesses!=compact['witnesses']:raise ValueError('independent witness coverage differs')
    progress({'stage':'independent_compact_storage_complete','witnesses':witnesses,'tables':len(tables)})
    sealed=seal_compressed(raw_path,destination/'compact.sqlite.gz',
        compact['output_sha256'],max_output_bytes=max_compact_bytes,min_free_bytes=min_free_bytes,
        progress=progress)
    result={'kind':'single_original_teacher_virtual_storage_qualification_candidate_v1',
        'task_id':expected_task_id,'archive_sha256':expected_archive_sha256,
        'source_binding_canonical_sha256':binding_sha256,'member':member,
        'compaction':compact,'independent_tables':tables,'independent_witnesses':witnesses,
        'encoding':sealed,'read_metrics':metrics,'original_database_extracted':False,
        'original_archive_saved':False,'full_cohort_qualified':False,
        'full_teacher_target_acceptance':False,'scientific_acceptance':False}
    proof_sha=durable_json(destination/'storage-qualification.json',result)
    # Delete only this candidate's newly created and fully verified compact
    # scratch after durable proof. Any earlier failure preserves all outputs.
    if raw_path.is_symlink() or observed_sha_file(raw_path, progress, 'own_scratch_SHA_before_release')!=compact['output_sha256']:
        raise ValueError('own compact scratch changed before release')
    raw_path.unlink()
    terminal={'status':'completed','storage_qualification_sha256':proof_sha,
        'own_verified_compact_scratch_released':True,'scientific_acceptance':False,
        'full_teacher_target_acceptance':False}
    durable_json(destination/'terminal.json',terminal)
    return result
