"""Candidate only: original lossless compaction algorithm over verified pages.

The deployed path-based compactor and original numerical oracles are unchanged.
Every source table/witness, schema and final source SHA check is retained. The
caller must separately qualify real archive/VFS performance and whole-cohort
coverage. Source/database materialization is never used by this entry.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import time
from periodic_storage_eta_candidate import PeriodicStage
from sqlite_read_eta_candidate import ReadStage
from seal_storage_eta_candidate import sha_file as observed_sha_file

from range_sqlite_candidate import canonical,digest,readonly_sqlite,VerifiedRangeFile

ROOT=Path(__file__).resolve().parents[3]
ORIGINAL_COMPACTOR_SHA='fce8ef35bfb2cfa9f1e1aacf25ff01d47722c04c4dca2bc4aeb7f4603360422a'
ORIGINAL_PATH=ROOT/'tools/event_track_v2x/compact_teacher_database.py'
if hashlib.sha256(ORIGINAL_PATH.read_bytes()).hexdigest()!=ORIGINAL_COMPACTOR_SHA:
    raise ValueError('original compaction algorithm source differs; requalify candidate')
spec=importlib.util.spec_from_file_location('original_lossless_compaction',ORIGINAL_PATH)
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
codec=original.codec;CODEC_PATH=original.CODEC_PATH
row_digest=original.row_digest;quoted=original.quoted;sha_file=original.sha_file


def compact_pages(pages,destination,binding,*,binding_sha256,member_name,
                  max_output_bytes,min_free_bytes=8*1024**3,progress=lambda report:None,
                  before_destination_create=lambda:None):
    if digest(canonical(binding))!=binding_sha256 or binding['kind']!='original_gzip_tar_range_binding_candidate_v1':
        raise ValueError('original archive binding pin differs')
    matching=[m for m in binding['files'] if m['name']==member_name]
    if len(matching)!=1:raise ValueError('unique original member required')
    member=matching[0];expected_sha256=member['sha256']
    if (pages.offset,pages.size)!=(member['offset'],member['bytes']):
        raise ValueError('original SQLite member extent differs')
    compressed=pages.gzip.fileobj()
    if (not isinstance(compressed,VerifiedRangeFile) or
            digest(canonical(compressed.manifest))!=binding['block_manifest_sha256'] or
            compressed.manifest!=binding['block_manifest']):
        raise ValueError('original verified compressed block source differs')
    destination=Path(destination).absolute()
    receipt_path=destination.with_suffix(destination.suffix+'.storage.json')
    if (any(p.is_symlink() for p in (destination,*destination.parents)) or
            destination.exists() or receipt_path.exists()):
        raise ValueError('exclusive ordinary destination required')
    if (type(max_output_bytes) is not int or not 4096<=max_output_bytes<=8*1024**3 or
            type(min_free_bytes) is not int or min_free_bytes<8*1024**3):
        raise ValueError('unchanged8GiB output cap and free-space reserve required')
    if shutil.disk_usage(destination.parent).free<max_output_bytes+min_free_bytes:
        raise ValueError('insufficient free space for bounded output and reserve')
    pages.verify_sha256(expected_sha256)
    started=time.monotonic();context=readonly_sqlite(pages);src=context.__enter__();dst=None
    try:
        progress({'stage':'source_SQLite_integrity_begin','total':None,
                  'eta_seconds':None,'eta_unknown_reason':'SQLite integrity work total unknown'})
        with ReadStage(pages, 'source_SQLite_integrity', progress):
            if src.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('source SQLite integrity failure')
        progress({'stage':'source_SQLite_integrity_complete','eta_seconds':0})
        schemas = src.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' ORDER BY type,name").fetchall()
        if any(kind not in ('table', 'index', 'view', 'trigger') for kind, _, _ in schemas):
            raise ValueError('unsupported source schema object; preserve source')
        if any(name in ('priority_witness_chunks','teacher_storage_binding') for _, name, _ in schemas):
            raise ValueError('already compact or reserved table present')
        if not any(name == 'priority_probe_witnesses' for _, name, _ in schemas):
            raise ValueError('not a teacher witness database')
        before_destination_create()
        destination.touch(exist_ok=False)
        dst = sqlite3.connect(destination)
        dst.execute('PRAGMA page_size=4096')
        dst.execute('PRAGMA max_page_count='+str(max_output_bytes//4096))
        dst.execute('PRAGMA cache_size=-8192')
        for kind, _, sql in schemas:
            if kind == 'table': dst.execute(sql)
        codec.create_tables(dst)
        report = {'format': codec.FORMAT, 'source_sha256': expected_sha256,
                  'source_bytes': pages.size, 'tables': {}, 'witnesses': 0,
                  'scientific_acceptance': False, 'original_database_byte_identity': False,
                  'codec_sha256': sha_file(CODEC_PATH), 'compactor_sha256': sha_file(__file__),
                  'source_access': 'verified_original_gzip_SQLite_pages_candidate_v1',
                  'source_binding_canonical_sha256': binding_sha256,
                  'source_member_name': member_name,
                  'algorithm_origin_sha256': ORIGINAL_COMPACTOR_SHA}
        for kind, table, sql in schemas:
            if kind != 'table': continue
            with ReadStage(pages, 'count_source_rows:'+table, progress):
                table_total = src.execute('SELECT count(*) FROM '+quoted(table)).fetchone()[0]
            if table == 'priority_probe_witnesses':
                with PeriodicStage('compact_witnesses', progress, total=table_total, unit='witnesses') as witness_eta:
                    for sha, size, payload in src.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses ORDER BY rowid'):
                        raw = codec.inflate(payload, size)
                        if codec.digest(raw) != sha or codec.canonical(json.loads(raw)) != raw:
                            raise ValueError('source witness identity/canonical bytes differ')
                        if codec.store(dst, json.loads(raw)) != sha or codec.read(dst, sha) != raw:
                            raise ValueError('witness byte readback differs')
                        report['witnesses'] += 1
                        witness_eta.advance(report['witnesses'])
                        if report['witnesses'] % 100 == 0:
                            dst.commit()
                            if shutil.disk_usage(destination.parent).free < min_free_bytes:
                                raise ValueError('free-space reserve exhausted')
                            progress({'stage':'compact_witnesses','rows':report['witnesses'],
                                      'output_bytes':destination.stat().st_size})
            else:
                info = src.execute('PRAGMA table_info('+quoted(table)+')').fetchall()
                without_rowid = 'WITHOUT ROWID' in sql.upper()
                # Explicit rowid retains row identity and deterministic row order.
                columns = ','.join(quoted(c[1]) for c in info)
                if not without_rowid: columns = 'rowid,' + columns
                query = 'SELECT '+columns+' FROM '+quoted(table)
                with PeriodicStage('copy_table:'+table, progress, total=table_total, unit='rows') as row_eta:
                    for i, row in enumerate(src.execute(query)):
                        dst.execute('INSERT INTO '+quoted(table)+' ('+columns+') VALUES ('+','.join('?' for _ in row)+')', row)
                        if i % 100 == 0: dst.commit()
                        row_eta.advance(i+1)
                dst.commit()
                with ReadStage(pages, 'source_table_digest:'+table, progress):
                    left = row_digest(src, table)
                with PeriodicStage('compact_table_digest:'+table, progress):
                    right = row_digest(dst, table)
                if left != right: raise ValueError('table readback differs: '+table)
                report['tables'][table] = left
                progress({'stage':'table_verified','table':table,'rows':left['rows']})
        with PeriodicStage('compact_schema_finalize', progress):
            for kind, _, sql in schemas:
                if kind in ('index', 'view', 'trigger'): dst.execute(sql)
            dst.commit()
        copied_schema = dst.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%' AND name!='priority_witness_chunks' ORDER BY type,name").fetchall()
        if copied_schema != schemas:
            raise ValueError('source schema not preserved')
        with PeriodicStage('compact_SQLite_integrity', progress):
            if dst.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('compact SQLite integrity failure')
        # Independent second pass after all writes: verify every snapshot, even
        # chunks first written by a different snapshot or transaction.
        n = 0
        with PeriodicStage('final_witness_readback', progress, total=report['witnesses'], unit='witnesses') as final_eta:
            for sha, size, payload in src.execute('SELECT sha,raw_bytes,payload FROM priority_probe_witnesses'):
                if codec.read(dst, sha) != codec.inflate(payload, size):
                    raise ValueError('final witness readback differs')
                n += 1
                final_eta.advance(n)
                if n % 500 == 0:
                    progress({'stage':'final_witness_readback','rows':n,'total':report['witnesses']})
        if n != report['witnesses'] or n != dst.execute('SELECT count(*) FROM priority_probe_witnesses').fetchone()[0]:
            raise ValueError('witness coverage differs')
        report['all_witness_raw_bytes_equal'] = True
        with ReadStage(pages, 'witness_payload_size_scan', progress):
            report['source_witness_payload_bytes'] = src.execute('SELECT sum(length(payload)) FROM priority_probe_witnesses').fetchone()[0] or 0
            report['compact_witness_payload_bytes'] = sum(dst.execute('SELECT coalesce(sum(length(payload)),0) FROM '+table).fetchone()[0]
                for table in ('priority_probe_witnesses','priority_witness_chunks'))
        dst.close(); dst = None
        if pages.verify_sha256(expected_sha256) != expected_sha256:
            raise ValueError('source changed during compaction')
        report.update(output_sha256=observed_sha_file(destination, progress, 'compact_output_SHA'), output_bytes=destination.stat().st_size,
                      elapsed_seconds=time.monotonic()-started)
        with receipt_path.open('x') as out: json.dump(report,out,indent=2)
        return report
    finally:
        if dst is not None: dst.close()
        context.__exit__(None,None,None)

