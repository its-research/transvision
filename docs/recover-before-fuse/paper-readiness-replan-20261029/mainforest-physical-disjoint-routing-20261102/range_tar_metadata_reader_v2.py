"""Seek tar headers and selected metadata only; never certifies whole archive SHA."""
import io,tarfile,hashlib
from pathlib import PurePosixPath
class RangedArchive(io.RawIOBase):
 def __init__(self,total,fetch):self.total=total;self.fetch=fetch;self.position=0;self.bytes_read=0;self.requests=0
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.position
 def seek(self,offset,whence=0):
  position=offset if whence==0 else self.position+offset if whence==1 else self.total+offset if whence==2 else -1
  if not 0<=position<=self.total:raise ValueError('range seek outside archive')
  self.position=position;return position
 def read(self,size=-1):
  if size<0 or size>65536:raise ValueError('whole archive or large payload read forbidden')
  n=min(size,self.total-self.position)
  if not n:return b''
  raw=self.fetch(self.position,self.position+n-1);assert len(raw)==n
  self.position+=n;self.bytes_read+=n;self.requests+=1;return raw

def read_selected(total,fetch,index,selected):
 assert type(total) is int and total>0 and set(selected)<=set(index)
 for name in selected:
  q=PurePosixPath(name);assert not q.is_absolute() and '..' not in q.parts and index[name]['bytes']<=65536
 stream=RangedArchive(total,fetch);found={};seen=set()
 with tarfile.open(fileobj=stream,mode='r:') as archive:
  for item in archive:
   assert item.isfile() and item.name in index and item.name not in seen
   assert item.size==index[item.name]['bytes'];seen.add(item.name)
   if item.name not in selected:
    stream.seek(archive.offset)  # Skip unselected body and TarFile.next tail-byte probe.
    continue
   raw=archive.extractfile(item).read();assert len(raw)==item.size and hashlib.sha256(raw).hexdigest()==index[item.name]['sha256'];found[item.name]=raw
   stream.seek(archive.offset)
 assert set(found)==set(selected) and seen==set(index)
 return found,dict(tar_headers_checked=len(seen),range_requests=stream.requests,bytes_read=stream.bytes_read,selected_members_SHA_verified=True,unselected_payloads_hashed=False,full_archive_SHA_verified=False)
