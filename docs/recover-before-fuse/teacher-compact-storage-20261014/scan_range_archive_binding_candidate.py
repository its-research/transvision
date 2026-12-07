"""Disk-free original archive/member/block binding candidate.

Complete registered compressed SHA and every original member SHA are required.
Offsets refer to the original decoded tar stream, never to an extracted copy.
No partial result grants admission. Run real assets only on a qualified route.
"""
import gzip
import hashlib
import io
import tarfile
from pathlib import PurePosixPath

from range_sqlite_candidate import (canonical,digest,MAX_ARCHIVE_BYTES,
    MAX_BLOCK_BYTES,MAX_MANIFEST_BLOCKS)


class BoundedTarInfo(tarfile.TarInfo):
    # tarfile buffers extended headers before yielding a member. Bound them
    # before that allocation, rather than only checking regular body sizes.
    def _proc_pax(self,archive):
        if self.size>65536:raise ValueError('tar metadata exceeds bound')
        return super()._proc_pax(archive)

    def _proc_gnulong(self,archive):
        if self.size>65536:raise ValueError('tar metadata exceeds bound')
        return super()._proc_gnulong(archive)


class BlockScanReader(io.RawIOBase):
    def __init__(self,source,expected_bytes,block_bytes):
        self.source=source;self.size=expected_bytes;self.block_bytes=block_bytes
        self.count=0;self.whole=hashlib.sha256();self.partial=bytearray();self.blocks=[]
        self.peak_partial_bytes=0

    def readable(self):return True

    def read(self,n=-1):
        if type(n) is not int or not 0<=n<=MAX_BLOCK_BYTES:
            raise ValueError('bounded compressed read required')
        data=self.source.read(min(n,self.size-self.count+1))
        if len(data)>n or self.count+len(data)>self.size:
            raise ValueError('compressed source exceeds registered size')
        self.count+=len(data);self.whole.update(data)
        at=0
        while at<len(data):
            length=min(len(data)-at,self.block_bytes-len(self.partial))
            self.partial.extend(data[at:at+length]);at+=length
            self.peak_partial_bytes=max(self.peak_partial_bytes,len(self.partial))
            if len(self.partial)==self.block_bytes:
                self.blocks.append(digest(self.partial));self.partial.clear()
        return data

    def finish(self,expected_sha):
        while self.read(1024**2):pass
        if self.count!=self.size or self.whole.hexdigest()!=expected_sha:
            raise ValueError('registered full compressed identity differs')
        blocks=list(self.blocks)
        if self.partial:blocks.append(digest(self.partial))
        return {'bytes':self.count,'sha256':expected_sha,
                'block_bytes':self.block_bytes,'blocks':blocks}


class DecodedBound(io.RawIOBase):
    def __init__(self,stream,limit):self.stream=stream;self.limit=limit;self.count=0
    def readable(self):return True
    def read(self,n=-1):
        if type(n) is not int or not 0<=n<=MAX_BLOCK_BYTES:
            raise ValueError('bounded decoded read required')
        data=self.stream.read(min(n,self.limit-self.count+1));self.count+=len(data)
        if self.count>self.limit:raise ValueError('decoded stream bound exceeded')
        return data


def scan(source,inventory,*,inventory_sha256,block_bytes=MAX_BLOCK_BYTES,
         max_decoded_bytes=MAX_ARCHIVE_BYTES,max_members=1024,progress=lambda r:None):
    if digest(canonical(inventory))!=inventory_sha256:
        raise ValueError('independent inventory pin differs')
    size=inventory['archive_bytes'];sha=inventory['archive_sha256']
    if (any(type(n) is not int or n<=0 for n in
            (size,block_bytes,max_decoded_bytes,max_members)) or
            size>MAX_ARCHIVE_BYTES or block_bytes>MAX_BLOCK_BYTES or
            max_decoded_bytes>MAX_ARCHIVE_BYTES or max_members>1024 or
            (size+block_bytes-1)//block_bytes>MAX_MANIFEST_BLOCKS):
        raise ValueError('archive scan contract exceeds bounds')
    expected={f['name']:f for f in inventory['files']}
    if len(expected)!=len(inventory['files']):raise ValueError('duplicate inventory file')
    reader=BlockScanReader(source,size,block_bytes);seen=set();files=[]
    with gzip.GzipFile(fileobj=reader,mode='rb') as gz:
        decoded=DecodedBound(gz,max_decoded_bytes)
        with tarfile.open(fileobj=decoded,mode='r|',tarinfo=BoundedTarInfo) as tar:
            for member in tar:
                path=PurePosixPath(member.name)
                if (path.is_absolute() or '..' in path.parts or '\\' in member.name or
                        path.as_posix() in ('','.') or path.as_posix() in seen or
                        not (member.isdir() or member.isfile()) or member.issparse()):
                    raise ValueError('unsafe, duplicate or unsupported tar member')
                seen.add(path.as_posix())
                if len(seen)>max_members:raise ValueError('member count exceeds bound')
                if member.isfile():
                    bound=expected.get(member.name)
                    if (bound is None or member.size!=bound['bytes'] or member.size<0 or
                            member.offset_data+member.size>max_decoded_bytes):
                        raise ValueError('member size/coverage differs')
                    h=hashlib.sha256();count=0
                    with tar.extractfile(member) as body:
                        while True:
                            block=body.read(1024**2)
                            if not block:break
                            count+=len(block);h.update(block)
                    if count!=member.size or h.hexdigest()!=bound['sha256']:
                        raise ValueError('original full member SHA differs')
                    files.append(dict(bound,offset=member.offset_data))
                    progress({'stage':'original_member_bound','name':member.name,
                              'bytes':count,'compressed_bytes_read':reader.count})
        # Consume padding and any subsequent gzip members too. Bounds and CRC
        # still apply after the tar end marker; no hidden decoded tail escapes.
        while decoded.read(1024**2):pass
    manifest=reader.finish(sha)
    if ({f['name'] for f in files}!=set(expected) or
            len(seen)!=inventory['members'] or
            sum(f['bytes'] for f in files)!=inventory['unpacked_file_bytes']):
        raise ValueError('original inventory coverage differs')
    return {'kind':'original_gzip_tar_range_binding_candidate_v1',
            'independent_inventory_canonical_sha256':inventory_sha256,
            'block_manifest':manifest,'block_manifest_sha256':digest(canonical(manifest)),
            'files':files,'members':len(seen),'decoded_archive_bytes':decoded.count,
            'compressed_block_buffer_peak_bytes':reader.peak_partial_bytes,
            'persistent_archive_bytes':0,'extracted_SQLite_bytes':0,
            'scientific_acceptance':False,'real_SQLite_read_qualified':False}
