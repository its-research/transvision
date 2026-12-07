from pathlib import Path
import importlib.util,hashlib,json,tarfile,copy
root=Path(__file__).absolute().parent;spec=importlib.util.spec_from_file_location('reader',root/'range_tar_metadata_reader_v2.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
large=tarfile.TarInfo('large.sqlite');large.size=8*1024**3;large.mtime=0;first=large.tobuf(format=tarfile.PAX_FORMAT);end=len(first)+large.size
small=tarfile.TarInfo('ranks/rank1/stderr.log');data=b'fixture failure only\n';small.size=len(data);small.mtime=.12345;head=small.tobuf(format=tarfile.PAX_FORMAT);tail=head+data+b'\0'*((-len(data))%512)+b'\0'*1024;total=end+len(tail);calls=[]
def fetch(lo,hi):
 calls.append((lo,hi));assert not(lo<end and hi>=len(first)),'unselected large payload read'
 if hi<len(first):return first[lo:hi+1]
 assert lo>=end;return tail[lo-end:hi-end+1]
index={'large.sqlite':dict(bytes=large.size,sha256='0'*64),small.name:dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())}
found,proof=m.read_selected(total,fetch,index,{small.name});assert found[small.name]==data and proof['bytes_read']<8192 and proof['full_archive_SHA_verified'] is False;checks=['8GiB virtual SQLite payload skipped, PAX headers parsed, selected bytes SHA exact']
for kind in ['bad_member_SHA','bad_size','missing_member']:
 bad=copy.deepcopy(index)
 if kind=='bad_member_SHA':bad[small.name]['sha256']='0'*64
 elif kind=='bad_size':bad[small.name]['bytes']+=1
 else:bad.pop('large.sqlite')
 try:m.read_selected(total,fetch,bad,{small.name})
 except AssertionError:checks.append('reject '+kind)
 else:raise AssertionError('bad index accepted')
stream=m.RangedArchive(total,fetch)
for size in [-1,65537]:
 try:stream.read(size)
 except ValueError:checks.append('reject large or unbounded read '+str(size))
 else:raise AssertionError('unsafe payload read accepted')
for name in ['/absolute','../escape']:
 bad=dict(index);bad[name]=dict(bytes=1,sha256='0'*64)
 try:m.read_selected(total,fetch,bad,{name})
 except AssertionError:checks.append('reject unsafe member '+name)
 else:raise AssertionError('unsafe member accepted')
result=dict(checks=checks,count=len(checks),source_SHA256=hashlib.sha256((root/'range_tar_metadata_reader_v2.py').read_bytes()).hexdigest(),actual_network_calls=0,actual_large_archive_read=False,scientific_acceptance=False)
(root/'range-reader-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
