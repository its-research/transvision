from pathlib import Path
import importlib.util,json,hashlib,io,tarfile,copy,sys,ast
root=Path(__file__).absolute().parent;source=root/'archive_stream_worker.py';spec=importlib.util.spec_from_file_location('archive_worker',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
entry=hashlib.sha256(source.read_bytes()).hexdigest();g=dict(approved=True,scope='mainforest6291_failure_archive_full_stream_readback_once',entry_SHA256=entry,source_task=m.TASK,artifact='attempt-preservation',bytes=m.SIZE,sha256=m.SHA,registered_index_SHA256=m.INDEX_SHA,destination=m.DEST,via='lbin@10.100.35.112',source_files_host='http://10.100.34.118:8081',maximum_attempts=1,automatic_retry=False,Mac_SHA_or_numerical_computation_allowed=False,payload_storage_on112_allowed=False,model_or_experiment_execution_allowed=False,source_deletion_allowed=False)
m.authority(g,entry);checks=['matching synthetic authority; not a real transfer grant']
for key,val in [('approved',False),('scope','other'),('entry_SHA256','0'*64),('source_task','other'),('artifact','other'),('bytes',1),('sha256','0'*64),('registered_index_SHA256','0'*64),('destination','/other'),('via','other'),('source_files_host','other'),('maximum_attempts',True),('maximum_attempts',2),('automatic_retry',True),('Mac_SHA_or_numerical_computation_allowed',True),('payload_storage_on112_allowed',True),('model_or_experiment_execution_allowed',True),('source_deletion_allowed',True)]:
 bad=dict(g);bad[key]=val
 try:m.authority(bad,entry)
 except AssertionError:checks.append('reject grant '+key+':'+str(val))
 else:raise AssertionError('bad grant accepted')
def archive(files):
 f=io.BytesIO();index={}
 with tarfile.open(fileobj=f,mode='w',format=tarfile.PAX_FORMAT) as t:
  for name,raw in files:
   member=tarfile.TarInfo(name);member.size=len(raw);member.mtime=.12345;t.addfile(member,io.BytesIO(raw));index[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 return f.getvalue(),index
raw,index=archive([('a.json',b'{"fixture":true}\n'),('data.sqlite',b'only synthetic SQLite bytes, not a database')]);sha=hashlib.sha256(raw).hexdigest();proof=m.verify_saved_stream(io.BytesIO(raw),index,len(raw),sha);assert proof['all_member_SHA_verified'] and len(proof['members'])==2;checks.append('full saved archive bytes and both member SHA independently verified')
for mode in ['payload_tamper_rebound_outer_SHA','bad_size','bad_member_SHA','missing_member','extra_member','truncated','trailing_bytes']:
 data=raw;expected=copy.deepcopy(index);size=len(raw);digest=sha
 if mode=='payload_tamper_rebound_outer_SHA':
  b=bytearray(raw);n=raw.index(b'only synthetic SQLite');b[n]^=1;data=bytes(b);digest=hashlib.sha256(data).hexdigest()
 elif mode=='bad_size':expected['data.sqlite']['bytes']+=1
 elif mode=='bad_member_SHA':expected['data.sqlite']['sha256']='0'*64
 elif mode=='missing_member':expected.pop('data.sqlite')
 elif mode=='extra_member':expected['extra']=dict(bytes=0,sha256=hashlib.sha256(b'').hexdigest())
 elif mode=='truncated':data=raw[:512]
 else:data=raw+b'extra'
 try:m.verify_saved_stream(io.BytesIO(data),expected,size,digest)
 except (AssertionError,tarfile.TarError,EOFError):checks.append('reject '+mode)
 else:raise AssertionError('bad archive accepted '+mode)
for name in ['../escape','/absolute']:
 b,expected=archive([(name,b'x')])
 try:m.verify_saved_stream(io.BytesIO(b),expected,len(b),hashlib.sha256(b).hexdigest())
 except AssertionError:checks.append('reject unsafe member '+name)
 else:raise AssertionError('unsafe archive accepted')
b,expected=archive([('duplicate',b'x'),('duplicate',b'x')])
try:m.verify_saved_stream(io.BytesIO(b),expected,len(b),hashlib.sha256(b).hexdigest())
except AssertionError:checks.append('reject duplicate archive member')
else:raise AssertionError('duplicate accepted')
controller=root/'stream_failure_archive_to_external_once.py';tree=ast.parse(controller.read_bytes());imports=[ast.unparse(n) for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom))];assert not any('hashlib' in n or 'tarfile' in n or 'numpy' in n or 'torch' in n for n in imports);checks.append('Mac controller imports no hash, archive or numerical libraries')
assert 'os.fsync(output.fileno())' in controller.read_text();checks.append('opaque output flushed and fsynced before saved-byte verification')
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_proof');ns=dict(SIZE=m.SIZE,SHA=m.SHA);exec(compile(ast.Module(body=[fn],type_ignores=[]),'<proof-validation>','exec'),ns)
sample=dict(saved_archive_bytes=m.SIZE,saved_archive_sha256=m.SHA,all_member_SHA_verified=True,members=[dict(name=str(i)) for i in range(234)],source_HTTP_full_SHA_verified=True,source_task=m.TASK,registered_index_sha256=m.INDEX_SHA,entry_SHA256=entry,archive_payload_saved_on112=False,Mac_computation=False,scientific_acceptance=False)
ns['validate_proof'](sample,g);checks.append('accept complete synthetic final provenance receipt')
for key,value in [('saved_archive_bytes',1),('saved_archive_sha256','0'*64),('all_member_SHA_verified',False),('members',[dict(name='duplicate')]*234),('source_HTTP_full_SHA_verified',False),('source_task','other'),('registered_index_sha256','0'*64),('entry_SHA256','0'*64),('archive_payload_saved_on112',True),('Mac_computation',True),('scientific_acceptance',True)]:
 bad=copy.deepcopy(sample);bad[key]=value
 try:ns['validate_proof'](bad,g)
 except AssertionError:checks.append('reject final receipt '+key)
 else:raise AssertionError('bad final receipt accepted '+key)
assert "Path('+repr(REMOTE)+').read_bytes()" in controller.read_text();checks.append('hash actual remote executable separately from transported local source before launch')
proof=dict(checks=checks,count=len(checks),worker_bytes=source.stat().st_size,worker_SHA256=entry,controller_bytes=controller.stat().st_size,controller_SHA256=hashlib.sha256(controller.read_bytes()).hexdigest(),actual_network_GETs=0,actual_archive_bytes_transferred=0,large_transfer_authorization_received=False,actual_model_or_experiment_started=False)
(root/'archive-stream-software-controls.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
