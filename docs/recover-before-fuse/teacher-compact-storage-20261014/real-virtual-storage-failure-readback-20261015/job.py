
import sys,os,json,pathlib,hashlib,signal,resource,time,zipfile
p=json.load(sys.stdin);root=pathlib.Path('/job');out=pathlib.Path('/output');code=pathlib.Path('/code')
c=json.loads((root/'qualification-contract.json').read_bytes())
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024**2),b''):h.update(block)
 return h.hexdigest()
cg=pathlib.Path('/sys/fs/cgroup')
assert os.sched_getaffinity(0)=={0}
assert (cg/'memory.max').read_text().strip()==str(2*1024**3)
assert (cg/'memory.swap.max').read_text().strip()=='0'
quota,period=map(int,(cg/'cpu.max').read_text().split());assert quota==period
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.environ['NVIDIA_VISIBLE_DEVICES']=='void'
assert not list(pathlib.Path('/dev').glob('nvidia*'))
resource.setrlimit(resource.RLIMIT_FSIZE,(8*1024**3,8*1024**3))
def deadline(*args):raise TimeoutError('original four-hour storage qualification wall reached')
signal.signal(signal.SIGALRM,deadline);signal.alarm(14400)
for name,digest in p['source_pins'].items():assert sha(root/name)==digest
assert sha(code/'output/linux-controls.json')==c['software_result_sha256']
software=json.loads((code/'output/linux-controls.json').read_bytes())
assert software['status']=='completed' and software['total_software_controls']==29
for name,digest in software['source_pins'].items():assert sha(code/name)==digest
# Reuse installed binaries only after comparing their code/data bytes to the
# pinned binary wheels. Pip-generated metadata is not an importable module.
deps=code/'output/deps';expected=set();generated=set()
for wheel in (code/'wheels').glob('*.whl'):
 with zipfile.ZipFile(wheel) as archive:
  for item in archive.infolist():
   if item.is_dir():continue
   name=item.filename;assert not pathlib.PurePosixPath(name).is_absolute() and '..' not in pathlib.PurePosixPath(name).parts
   expected.add(name);target=deps/name
   assert target.is_file() and not target.is_symlink()
   if not name.endswith('.dist-info/RECORD'):
    with archive.open(item) as stream:
     h=hashlib.sha256()
     for block in iter(lambda:stream.read(1024**2),b''):h.update(block)
    assert sha(target)==h.hexdigest()
   if name.endswith('.dist-info/METADATA'):
    prefix=name.rsplit('/',1)[0]
    generated.update(prefix+'/'+leaf for leaf in ('INSTALLER','REQUESTED','direct_url.json'))
actual={str(path.relative_to(deps)) for path in deps.rglob('*') if path.is_file()}
assert actual==expected|generated|{'bin/apsw'}
assert not any(path.is_symlink() for path in deps.rglob('*'))
sys.path.insert(0,str(deps));sys.path.insert(0,str(code/'docs/recover-before-fuse/teacher-compact-storage-20261014'))
from range_sqlite_candidate import canonical,digest,http_range_fetcher
from run_virtual_teacher_storage_qualification import qualify
binding_raw=(root/'binding.json').read_bytes();assert digest(binding_raw)==c['binding_file_sha256']
binding=json.loads(binding_raw);assert digest(canonical(binding))==c['binding_canonical_sha256']
def progress(value):
 value.update(observed_at=time.time(),memory_current_bytes=int((cg/'memory.current').read_text()))
 print(json.dumps(value),flush=True)
try:
 fetch=http_range_fetcher(p['url'],p['token'],expected_bytes=c['archive_bytes'])
 result=qualify(binding,binding_sha256=c['binding_canonical_sha256'],
     expected_task_id=c['task_id'],expected_archive_sha256=c['archive_sha256'],
     expected_scan_source_pins=c['expected_scan_source_pins'],member_name=c['member_name'],
     fetch=fetch,destination=out/'qualified',max_compact_bytes=8*1024**3,
     min_free_bytes=8*1024**3,progress=progress)
 terminal={'status':'completed','memory_peak_bytes':int((cg/'memory.peak').read_text()),
     'storage_result_sha256':sha(out/'qualified/storage-qualification.json'),
     'scientific_acceptance':False,'full_teacher_target_acceptance':False}
except BaseException as exc:
 terminal={'status':'failed','error_type':type(exc).__name__,
     'error':str(exc).replace(p['token'],'[REDACTED]'),'scientific_acceptance':False}
 (out/'job-terminal.json').write_text(json.dumps(terminal));raise
else:
 (out/'job-terminal.json').write_text(json.dumps(terminal))
