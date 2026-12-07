"""Independent local full-byte/member readback of a registered attempt tar.
No pickle/database execution, replay, task mutation, deletion or acceptance upgrade.
"""
from pathlib import Path,PurePosixPath
import hashlib,json,tarfile,shutil,datetime
GIB=1024**3

def sha(path,progress=lambda row:None):
 h=hashlib.sha256();n=0;next_report=GIB
 with Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024**2),b''):
   h.update(block);n+=len(block)
   if n>=next_report:progress(dict(stage='registered_archive_local_SHA',bytes=n));next_report=n+GIB
 return h.hexdigest()
def regular_name(name):
 rel=PurePosixPath(name)
 assert name and not rel.is_absolute() and '..' not in rel.parts and '\\' not in name and rel.as_posix()==name
 return rel

def verify_archive(archive,index,output,*,registered_sha256,registered_bytes,progress=lambda row:None):
 archive=Path(archive);output=Path(output);assert archive.is_file() and not archive.is_symlink()
 assert archive.stat().st_size==registered_bytes==index['archive_bytes']
 assert sha(archive,progress)==registered_sha256==index['archive_sha256']
 source=PurePosixPath(index['source_root']);assert source.is_absolute() and '..' not in source.parts
 assert index['all_member_SHA_readback_passed'] is True and index['original_directory_retained'] is True
 expected={}
 for row in index['members']:
  name=row['name'];regular_name(name);assert name not in expected
  assert type(row['bytes']) is int and row['bytes']>=0 and len(row['sha256'])==64 and all(c in '0123456789abcdef' for c in row['sha256'])
  expected[name]=row
 assert sum(r['bytes'] for r in expected.values())==index['total_unpacked_file_bytes']
 selected={n for n in expected if PurePosixPath(n).suffix in ('.json','.jsonl','.log')}
 selected_bytes=sum(expected[n]['bytes'] for n in selected)
 assert shutil.disk_usage(output.parent).free>=selected_bytes+5*GIB
 output.mkdir(exist_ok=False);seen=set();total=0;next_report=GIB
 with tarfile.open(archive,'r|') as tar:
  for member in tar:
   rel=regular_name(member.name);assert member.isfile() and member.name in expected and member.name not in seen
   row=expected[member.name];assert member.size==row['bytes'];h=hashlib.sha256();n=0;target=None
   if member.name in selected:
    target=output/rel;target.parent.mkdir(parents=True,exist_ok=True)
    assert not any(x.is_symlink() for x in (target,*target.parents));target=target.open('xb')
   try:
    with tar.extractfile(member) as stream:
     for block in iter(lambda:stream.read(4*1024**2),b''):
      h.update(block);n+=len(block);total+=len(block)
      if target is not None:target.write(block)
      if total>=next_report:progress(dict(stage='registered_archive_all_member_SHA',bytes=total,members=len(seen)));next_report=total+GIB
   finally:
    if target is not None:target.close()
   assert n==row['bytes'] and h.hexdigest()==row['sha256'];seen.add(member.name)
 assert seen==set(expected) and total==index['total_unpacked_file_bytes']
 proof=dict(at=datetime.datetime.now().astimezone().isoformat(),registered_archive=str(archive),registered_archive_bytes=registered_bytes,registered_archive_sha256=registered_sha256,all_member_SHA_independently_readback_passed=True,member_count=len(seen),unpacked_bytes=total,metadata_member_count=len(selected),metadata_bytes=selected_bytes,metadata_root=str(output),original_container_source_root=str(source),raw_database_bytes_retained_in_registered_tar=True,numerical_or_semantic_acceptance=False,teacher_modified=False)
 (output.with_name(output.name+'-member-readback.json')).write_text(json.dumps(proof,indent=2)+'\n')
 return proof

def map_evidence(remote_path,*,source_root,metadata_root,member_rows):
 remote=PurePosixPath(remote_path);base=PurePosixPath(source_root)
 assert remote.is_absolute() and '..' not in remote.parts and remote.is_relative_to(base)
 relative=remote.relative_to(base).as_posix();regular_name(relative)
 assert relative in member_rows
 local=Path(metadata_root)/relative;assert local.is_file() and not any(p.is_symlink() for p in (local,*local.parents))
 row=member_rows[relative];assert local.stat().st_size==row['bytes'] and sha(local)==row['sha256']
 return local
