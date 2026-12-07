"""Actual tar byte-reader negative controls; no ClearML or process mutation."""
import ast,hashlib,io,json,tarfile,tempfile
from pathlib import Path,PurePosixPath
P=Path(__file__).resolve().parent
source=(P/'collect_and_stop_old_teacher.py').read_text();tree=ast.parse(source)
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_partial_archive')
ns={'tarfile':tarfile,'hashlib':hashlib,'PurePosixPath':PurePosixPath};exec(compile(ast.Module(body=[fn],type_ignores=[]),'readback-only','exec'),ns);verify=ns[fn.name]
entries=[('rank-2/0002/state.sqlite',b'preserved-sqlite-bytes'),('rank-2/0002/state.sqlite-journal',b'preserved-journal-bytes')]
records=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in entries]
passed=[]
with tempfile.TemporaryDirectory(prefix='teacher-readback-controls-') as tmp:
 root=Path(tmp)
 def case(name,items,expect,expected=records):
  path=root/(name+'.tar.gz')
  with tarfile.open(path,'w:gz') as tar:
   for n,data in items:
    info=tarfile.TarInfo(n);info.size=len(data);tar.addfile(info,io.BytesIO(data))
  before=path.read_bytes();accepted=True
  try:verify(path,expected)
  except AssertionError:accepted=False
  assert accepted==expect,name
  assert path.read_bytes()==before,'reader changed archive'
  passed.append(name)
 case('sqlite_and_journal_preserved',entries,True)
 case('missing_journal',entries[:1],False)
 case('altered_journal',[entries[0],(entries[1][0],b'changed-journal')],False)
 case('duplicate_member',entries+[entries[0]],False)
 case('unregistered_member',entries+[('extra',b'extra')],False)
 case('empty_archive',[],False)
 bad=[dict(r) for r in records];bad[0]['sha256']='0'*64
 case('wrong_registered_SHA',entries,False,bad)
 bad=[dict(r) for r in records];bad[0]['bytes']+=1
 case('wrong_registered_size',entries,False,bad)
 path=root/'symlink.tar.gz'
 with tarfile.open(path,'w:gz') as tar:
  info=tarfile.TarInfo(entries[0][0]);info.type=tarfile.SYMTYPE;info.linkname='/etc/passwd';tar.addfile(info)
 accepted=True
 try:verify(path,records)
 except AssertionError:accepted=False
 assert not accepted;passed.append('reject_symlink')
out={'collector_sha256':hashlib.sha256(source.encode()).hexdigest(),'passed':passed,'remote_archive_readback_executed':False,'original_archives_unchanged':True}
(P/'preservation-readback-controls.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
