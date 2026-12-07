"""Restore exact indexed bytes from an authenticated archive stream.

No namespace rewriting, model execution or environment admission occurs here.
Only byte-identical existing files may be reused; partial/failed files survive.
"""
import hashlib
from pathlib import Path
import re
import shutil
import tarfile

from inspect_terminal_storage import safe_name
from verify_indexed_archive import HashedStream


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def restore(source, rows, *, namespace, archive_bytes, archive_sha256):
    namespace=Path(namespace).absolute()
    assert namespace.is_dir() and not any(p.is_symlink() for p in (namespace,*namespace.parents))
    assert type(archive_bytes) is int and archive_bytes>0
    assert re.fullmatch('[0-9a-f]{64}',archive_sha256)
    by_member={r['member']:r for r in rows}
    targets={r['relative_path'] for r in rows}
    assert by_member and len(by_member)==len(targets)==len(rows)
    additional=0
    for row in rows:
        safe_name(row['member']);safe_name(row['relative_path'])
        assert type(row['bytes']) is int and row['bytes']>=0 and re.fullmatch('[0-9a-f]{64}',row['sha256'])
        target=namespace/row['relative_path']
        assert not any(p.is_symlink() for p in (target,*target.parents))
        if target.exists():
            assert target.is_file() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256']
        else:
            assert not target.with_name(target.name+'.CPU-restore.partial').exists()
            additional+=row['bytes']
    assert shutil.disk_usage(namespace).free>additional
    reader=HashedStream(source,archive_bytes)
    seen,files=set(),set()
    with tarfile.open(fileobj=reader,mode='r|gz') as archive:
        for member in archive:
            name=str(safe_name(member.name))
            assert name not in seen and (member.isdir() or member.isfile())
            seen.add(name)
            if member.isdir():
                # Directory headers must actually own an expected file.
                assert any(p.startswith(name+'/') for p in by_member)
                continue
            assert name in by_member
            row=by_member[name]
            assert member.size==row['bytes']
            target=namespace/row['relative_path']
            assert not any(p.is_symlink() for p in (target,*target.parents))
            target.parent.mkdir(parents=True,exist_ok=True)
            existing=target.exists()
            if existing:
                assert target.is_file() and target.stat().st_size==row['bytes'] and sha(target)==row['sha256']
                output=None
            else:
                partial=target.with_name(target.name+'.CPU-restore.partial')
                output=partial.open('xb')
            checksum,total=hashlib.sha256(),0
            try:
                with archive.extractfile(member) as stream:
                    for data in iter(lambda:stream.read(1024**2),b''):
                        total+=len(data);assert total<=row['bytes'];checksum.update(data)
                        if output is not None:output.write(data)
            finally:
                if output is not None:output.close()
            assert total==row['bytes'] and checksum.hexdigest()==row['sha256']
            if not existing:partial.rename(target)
            assert sha(target)==row['sha256']
            files.add(name)
    while reader.read(1024**2):pass
    assert reader.bytes==archive_bytes and reader.checksum.hexdigest()==archive_sha256
    assert files==set(by_member)
    assert all(sha(namespace/r['relative_path'])==r['sha256'] for r in rows)
    return dict(members=len(files),restored_bytes=sum(r['bytes'] for r in rows),
                archive_sha256=archive_sha256,all_archive_and_member_bytes_verified=True,
                model_or_dataset_numerical_admission=False,scientific_acceptance=False)


def cache_rows(manifest, preparation):
    prefix=preparation['cache_restore_member_prefix']
    rows=[dict(member=r['bundle_relative_path'][len(prefix):],relative_path=r['bundle_relative_path'],
               bytes=r['bytes'],sha256=r['sha256']) for r in manifest['files']
          if r['bundle_relative_path'].startswith(prefix)]
    assert len(rows)==preparation['raw_cache_members']
    assert sum(r['bytes'] for r in rows)==preparation['raw_cache_restored_bytes']
    return rows


def sidecar_rows(manifest, preparation):
    prefix=preparation['cache_restore_member_prefix']
    rows=[dict(member=r['bundle_relative_path'],relative_path=r['bundle_relative_path'],
               bytes=r['bytes'],sha256=r['sha256']) for r in manifest['files']
          if not r['bundle_relative_path'].startswith(prefix)]
    assert len(rows)==preparation['sidecar_members']
    assert sum(r['bytes'] for r in rows)==preparation['sidecar_raw_bytes']
    return rows
