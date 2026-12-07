"""Candidate storage view for original report-reader existence/size predicates.

This transports real original-file metadata, never creates database placeholders
and never exposes a database body. It is not a source-byte SHA proof. Every
numeric function/report remains unchanged. A future caller must take fresh
before/after original-storage observations and reject any identity change.
No production/full46 join uses this candidate yet.
"""
from pathlib import Path,PosixPath
from types import SimpleNamespace
from contextlib import contextmanager
import copy,hashlib,json,stat,sys

ORIGINAL_SIX_SHA='7b4f2b9a995bbcc4754d2e45d1fe75e2948572759121f9d7d1b2e06a2ed20f75'

def make_metadata_view(observation, expected):
    assert sys.platform=='linux','Metadata assertions execute on112 only'
    assert observation['kind']=='original_five_scope_database_current_file_metadata_only'
    rows=observation['files'];assert len(rows)==len(expected)
    assert len({r['sequence'] for r in rows})==len(rows)
    assert {r['sequence'] for r in rows}==set(expected)
    by_path={}
    for row in rows:
        source=expected[row['sequence']]
        assert row['original_database_reference']==source
        assert 'observation_error' not in row and row['source_payload_read'] is False
        assert row['symlink_components']==[]
        actual=copy.deepcopy(row['observed_stat'])
        assert stat.S_ISREG(actual['mode']) and actual['size']==source['bytes']
        assert type(actual['size']) is int and actual['size']>=0
        path=Path(source['path'])
        assert path.is_absolute() and str(path)==source['path'] and '..' not in path.parts
        assert path.is_relative_to('/Volumes/Data/test/recover-before-fuse')
        assert str(path) not in by_path
        by_path[str(path)]=actual
    counts={'original_database_stat_calls':0,'original_database_payload_reads':0}
    class OriginalStoragePath(PosixPath):
        def stat(self,*,follow_symlinks=True):
            key=str(self.absolute())
            if key not in by_path:
                return super().stat(follow_symlinks=follow_symlinks)
            counts['original_database_stat_calls']+=1
            s=by_path[key]
            # Only actual observed metadata is provided. No invented file,
            # timestamps, inode, mode or size is synthesized.
            return SimpleNamespace(st_mode=s['mode'],st_size=s['size'],st_ino=s['inode'],
                 st_dev=s['device'],st_nlink=s['nlink'],st_uid=s['uid'],st_gid=s['gid'],
                 st_mtime_ns=s['mtime_ns'],st_ctime_ns=s['ctime_ns'])
        def open(self,*args,**kwargs):
            if str(self.absolute()) in by_path:
                counts['original_database_payload_reads']+=1
                raise PermissionError('This transport supplies original existence/size metadata only; database body access is not implemented')
            return super().open(*args,**kwargs)
    return OriginalStoragePath,counts

def compare_before_after(before,after):
    assert before['kind']==after['kind']=='original_five_scope_database_current_file_metadata_only'
    left={r['sequence']:r for r in before['files']};right={r['sequence']:r for r in after['files']}
    assert len(left)==len(before['files']) and len(right)==len(after['files']) and set(left)==set(right)
    for sid,row in left.items():
        current=right[sid]
        for key in ['original_database_reference','observed_stat','symlink_components','source_payload_read']:
            assert current[key]==row[key],(sid,key)
        assert 'observation_error' not in row and 'observation_error' not in current
    return True

@contextmanager
def installed(original,observation,expected):
    assert sys.platform=='linux'
    source=Path(original.__file__);assert hashlib.sha256(source.read_bytes()).hexdigest()==ORIGINAL_SIX_SHA
    previous=original.Path
    view,counts=make_metadata_view(observation,expected)
    original.Path=view
    try:
        yield counts
    finally:
        original.Path=previous
        assert hashlib.sha256(source.read_bytes()).hexdigest()==ORIGINAL_SIX_SHA

def protocol_limits():
    return dict(protocol='original_database_metadata_transport_candidate_v1',
        original_report_helper_source_unchanged=True,only_report_helper_Path_binding_changes=True,
        global_pathlib_or_numeric_modules_patched=False,original_storage_metadata_required=True,
        fresh_before_after_storage_identity_check_required=True,
        database_payload_bytes_available=False,database_payload_SHA_rechecked=False,
        placeholder_databases_created=False,original_full46_report_join_qualified=False,
        numerical_oracles_reexecuted=False,full_teacher_scientific_acceptance=False)
