"""Bounded, full-SHA gzip/tar read of one registered historical SQLite member.
No numerical execution, archive extraction, cleanup, or network retry.
"""
import gzip,hashlib,tarfile
from pathlib import PurePosixPath

class ExactArchiveReader:
    def __init__(self,source,expected_bytes):
        assert type(expected_bytes) is int and expected_bytes>0
        self.source=source;self.expected=expected_bytes;self.bytes=0;self.digest=hashlib.sha256()
    def read(self,size=-1):
        if self.bytes==self.expected:return b''
        count=min(1024**2,self.expected-self.bytes)
        if size>=0:count=min(count,size)
        data=self.source.read(count)
        assert isinstance(data,bytes) and len(data)<=count
        self.bytes+=len(data);self.digest.update(data);return data

def verify_archive_member(source,target,*,archive_bytes,archive_sha,member_name,member_bytes,member_sha):
    name=PurePosixPath(member_name);assert not name.is_absolute() and '..' not in name.parts
    stream=ExactArchiveReader(source,archive_bytes);found=False;total=0;h=hashlib.sha256()
    with gzip.GzipFile(fileobj=stream,mode='rb') as gz:
        with tarfile.open(fileobj=gz,mode='r|') as archive:
            seen=set()
            for member in archive:
                path=PurePosixPath(member.name)
                assert not path.is_absolute() and '..' not in path.parts
                assert member.isdir() or member.isfile()
                assert member.name not in seen;seen.add(member.name)
                if member.name!=member_name:continue
                assert not found and member.isfile() and member.size==member_bytes
                found=True
                with archive.extractfile(member) as body:
                    while True:
                        block=body.read(1024**2)
                        if not block:break
                        total+=len(block);assert total<=member_bytes
                        h.update(block);assert target.write(block)==len(block)
                assert total==member_bytes and h.hexdigest()==member_sha
        # tar EOF alone is not gzip CRC/ISIZE completion.
        while gz.read(1024**2):pass
    while stream.read(1024**2):pass
    assert found and stream.bytes==archive_bytes and stream.digest.hexdigest()==archive_sha
    return dict(archive_bytes=stream.bytes,archive_sha256=stream.digest.hexdigest(),member_name=member_name,
        member_bytes=total,member_sha256=h.hexdigest(),gzip_CRC_and_ISIZE_checked=True,
        full_declared_compressed_stream_consumed=True,selected_member_full_SHA_passed=True,
        other_archive_members_not_materialized=True,numeric_or_model_executed=False)
