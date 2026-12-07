"""Full original archive and seven source members; pure streaming, no extraction or numerics."""
from pathlib import PurePosixPath
import hashlib,re,tarfile

def safe(name):
 p=PurePosixPath(name)
 assert name and not p.is_absolute() and '..' not in p.parts and '\\' not in name and str(p)==name.rstrip('/')
 return str(p)

def validate_pins(rows,archive_bytes,archive_sha):
 assert type(archive_bytes) is int and archive_bytes>0 and re.fullmatch('[0-9a-f]{64}',archive_sha)
 assert len(rows)==7
 pins={}
 for row in rows:
  name=safe(row['archive_member']);assert name not in pins
  assert type(row['bytes']) is int and row['bytes']>=0 and re.fullmatch('[0-9a-f]{64}',row['sha256'])
  pins[name]=row
 return pins

class DigestReader:
 def __init__(self,stream,expected,progress):self.stream=stream;self.expected=expected;self.sha=hashlib.sha256();self.count=0;self.progress=progress;self.last=0
 def read(self,size):
  assert type(size) is int and size>=0
  b=self.stream.read(size);self.count+=len(b);assert self.count<=self.expected,'archive longer than registered size';self.sha.update(b)
  if self.progress and self.count-self.last>=64*1024**2:self.progress({'stage':'original_archive_full_SHA','compressed_bytes':self.count,'total_compressed_bytes':self.expected});self.last=self.count
  return b

def verify(stream,archive_bytes,archive_sha,rows,progress=None):
 pins=validate_pins(rows,archive_bytes,archive_sha);reader=DigestReader(stream,archive_bytes,progress);seen={};files=0;directories=0
 with tarfile.open(fileobj=reader,mode='r|gz') as tf:
  for member in tf:
   name=safe(member.name)
   if member.isdir():directories+=1;continue
   assert member.type in (tarfile.REGTYPE,tarfile.AREGTYPE),'non-regular archive member'
   files+=1
   if name not in pins:continue
   assert name not in seen,'duplicate selected original member'
   pin=pins[name];assert member.size==pin['bytes'],'original member size changed';h=hashlib.sha256();count=0
   with tf.extractfile(member) as f:
    for b in iter(lambda:f.read(1024**2),b''):count+=len(b);assert count<=pin['bytes'];h.update(b)
   assert count==pin['bytes'] and h.hexdigest()==pin['sha256'],'original member SHA mismatch'
   seen[name]={'bytes':count,'sha256':h.hexdigest()}
   if progress:progress({'stage':'original_source_member_SHA','verified_members':len(seen),'expected_members':7})
 while reader.read(4*1024**2):pass
 assert reader.count==archive_bytes and reader.sha.hexdigest()==archive_sha,'original full archive SHA or EOF mismatch'
 assert set(seen)==set(pins),'missing original source member'
 return {'archive_bytes':reader.count,'archive_sha256':reader.sha.hexdigest(),'full_archive_SHA_and_exact_EOF_passed':True,'all_original_seven_SHA_passed':True,'original_seven':seen,'archive_file_members':files,'archive_directory_members':directories,'payload_saved':False,'model_or_numeric_execution':False}
