"""Verify an approved image stream in112 memory, without a local large archive.

No Docker commands, export, image loading, deletion, network or permission grant.
The caller must check fresh RAM and exact export receipt before sending bytes.
"""
import hashlib,importlib.util,io,tarfile,types
from pathlib import Path,PurePosixPath

ORIGINAL_SHA='46b7f84a129f35980aff58bf565077e7a093225e489cdb7ee15e7db7d0fb34cf'
MAX_ARCHIVE_BYTES=32*1024**3

def required_available_RAM(archive_bytes):
    if type(archive_bytes) is not int or not 0<archive_bytes<=MAX_ARCHIVE_BYTES:
        raise ValueError('explicit bounded archive length required')
    return 2*archive_bytes+8*1024**3

def verify_stream(stream, *, archive_bytes, archive_sha256, image_id,
                  expected_diff_ids, original_verifier):
    required_available_RAM(archive_bytes)
    if (len(archive_sha256)!=64 or any(c not in '0123456789abcdef' for c in archive_sha256)
            or not expected_diff_ids or len(expected_diff_ids)>256):
        raise ValueError('exact archive and source layer identities required')
    buffer=io.BytesIO();digest=hashlib.sha256();count=0
    while True:
        chunk=stream.read(min(4*1024**2,archive_bytes-count+1))
        if not chunk:break
        count+=len(chunk)
        if count>archive_bytes:raise ValueError('extra archive bytes')
        digest.update(chunk);buffer.write(chunk)
    if count!=archive_bytes or digest.hexdigest()!=archive_sha256:
        raise ValueError('saved stream size or SHA differs from source export')
    path=Path(original_verifier);raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ORIGINAL_SHA:
        raise ValueError('original OCI verifier changed')
    spec=importlib.util.spec_from_file_location('original_image_verifier',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Only the data access adapter changes. The original verification function
    # executes unchanged, including metadata identities and layer diff IDs.
    def open_memory(_path,mode):
        if mode!='r:*':raise ValueError('unexpected original archive mode')
        buffer.seek(0)
        return tarfile.open(fileobj=buffer,mode=mode)
    module.tarfile=types.SimpleNamespace(open=open_memory)
    result=module.verify('<approved-saved-stream>',image_id)
    if [r['diff_id'] for r in result['layers']]!=list(expected_diff_ids):
        raise ValueError('verified archive layers differ from source Docker RootFS')
    # Also bind the exact compressed blob bytes, not only their decoded diffID.
    # This catches changed gzip metadata even when decoded layer content agrees.
    buffer.seek(0);members=[];seen=set()
    with tarfile.open(fileobj=buffer,mode='r:*') as archive:
        for member in archive:
            name=member.name;parts=PurePosixPath(name)
            if parts.is_absolute() or '..' in parts.parts or name in seen:
                raise ValueError('unsafe or duplicate member')
            seen.add(name)
            if member.isdir():continue
            if not member.isfile():raise ValueError('special image member')
            h=hashlib.sha256();size=0
            with archive.extractfile(member) as content:
                while data:=content.read(4*1024**2):h.update(data);size+=len(data)
            if size!=member.size:raise ValueError('member size differs')
            if name.startswith('blobs/sha256/'):
                claimed=name.removeprefix('blobs/sha256/')
                if len(claimed)!=64 or h.hexdigest()!=claimed:
                    raise ValueError('raw OCI blob digest differs')
            members.append(dict(name=name,bytes=size,sha256=h.hexdigest()))
    result.update(archive_bytes=count,archive_sha256=digest.hexdigest(),
                  all_regular_members_read_and_hashed=True,members=members,
                  raw_OCI_blob_digests_verified=True,source_RootFS_diff_ids_matched=True,
                  verification_storage='112_RAM_only',large112_disk_copy_created=False,
                  Mac_SHA_or_OCI_execution=False,export_or_delete_authorized_by_verifier=False)
    buffer.close()
    return result
