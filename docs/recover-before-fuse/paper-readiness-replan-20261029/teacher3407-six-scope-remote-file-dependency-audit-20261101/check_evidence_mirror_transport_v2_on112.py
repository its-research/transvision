"""Synthetic transport controls on112; no original evidence payload transfer."""
from pathlib import Path
import shlex,subprocess,json
HERE=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import sys,ast,io,json,hashlib,tempfile,datetime,os,stat
raw=sys.stdin.buffer.read();tree=ast.parse(raw);compile(tree,'candidate','exec')
remote=next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REMOTE' for t in n.targets));rt=ast.parse(remote);compile(rt,'remote-receiver','exec')
fn=next(n for n in rt.body if isinstance(n,ast.FunctionDef) and n.name=='receive');root=Path(tempfile.mkdtemp(prefix='rbf-evidence-mirror-synthetic-control-'));base=Path('/Volumes/Data/test/recover-before-fuse');verified=[]
readback=next(n for n in rt.body if isinstance(n,ast.FunctionDef) and n.name=='saved_readback')
ns=dict(Path=Path,root=root,base=base,hashlib=hashlib,verified=verified,os=os,stat=stat);exec(compile(ast.Module(body=[readback,fn],type_ignores=[]),'original-receive-and-readback-functions','exec'),ns)
controls=[]
def ref(name,data):return dict(path=str(base/name),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
def reject(name,stream,r):
 try:ns['receive'](stream,r)
 except (AssertionError,EOFError,FileExistsError):controls.append(name)
 else:raise AssertionError('invalid source accepted '+name)
for name,data in [('ordinary.bin',b'frozen evidence bytes'),('empty.log',b''),('chunked.bin',b'x'*(1024*1024+3))]:
 r=ref(name,data);ns['receive'](io.BytesIO(data),r);assert (root/'mirror'/name).read_bytes()==data;controls.append('exact SHA bytes '+name)
reject('truncated stream',io.BytesIO(b'x'),ref('truncated.bin',b'xx'))
reject('same size corrupted bytes',io.BytesIO(b'yy'),ref('corrupt.bin',b'xx'))
reject('exclusive destination preserves old file',io.BytesIO(b'frozen evidence bytes'),ref('ordinary.bin',b'frozen evidence bytes'))
stream=io.BytesIO(b'firstsecond');ns['receive'](stream,ref('first.bin',b'first'));ns['receive'](stream,ref('second.bin',b'second'));assert stream.read(1)==b'';controls.append('sequential exact per-file boundaries and EOF')
stream=io.BytesIO(b'first!');ns['receive'](stream,ref('first-extra.bin',b'first'));assert stream.read(1)!=b'';controls.append('trailing byte observable by mandatory receiver EOF guard')
assert 'assert sys.stdin.buffer.read(1)==b\'\'' in remote;controls.append('whole-stream EOF guard present')
assert 'assert shutil.disk_usage(root.parent).free>required+2*1024**3' in remote;controls.append('remote free-space guard present')
assert "root.mkdir()" in remote and "not root.exists()" in remote;controls.append('exclusive attempt root guard present')
assert "a['approved'] is True" in remote and "a['manifest_sha256']==header['expected_manifest_sha256']" in remote;controls.append('manifest-specific authorization guard present')
assert 'hashlib.sha256(raw).hexdigest()' in remote;controls.append('exact raw manifest SHA guard present')
assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and ((isinstance(n,ast.Import) and any(x.name=='hashlib' for x in n.names)) or (isinstance(n,ast.ImportFrom) and n.module=='hashlib')) for n in tree.body);controls.append('Mac controller has no hashlib import')
for name,data,changed in [('post-write-corrupt.bin',b'original',b'changed!'),('post-write-long.bin',b'original',b'original!'),('post-write-short.bin',b'original',b'origina')]:
 r=ref(name,data);ns['receive'](io.BytesIO(data),r);dst=root/'mirror'/name;dst.write_bytes(changed)
 try:ns['saved_readback'](dst,r)
 except (AssertionError,EOFError):controls.append('saved file change rejected '+name)
 else:raise AssertionError('bad saved bytes accepted')
symlink=root/'mirror/symlink.bin';symlink.symlink_to(root/'mirror/ordinary.bin')
try:ns['saved_readback'](symlink,ref('symlink.bin',b'frozen evidence bytes'))
except AssertionError:controls.append('saved source symlink rejected')
else:raise AssertionError('symlink accepted')
assert all(row['saved_file_complete_SHA_and_exact_EOF_readback_on112'] for row in verified);controls.append('success entries require saved-file full readback')
assert "for row in verified:saved_readback(Path(row['mirrored_path']),row['reference'])" in remote;controls.append('final pass rereads all saved payloads after complete stream')
print(json.dumps(dict(kind='small_evidence_mirror_synthetic_transport_controls_on112',at=datetime.datetime.now().astimezone().isoformat(),source_bytes=len(raw),source_SHA256=hashlib.sha256(raw).hexdigest(),remote_receiver_SHA256=hashlib.sha256(remote.encode()).hexdigest(),controls_passed=len(controls),controls=controls,synthetic_root=str(root),original_payload_transfer_executed=False,actual_stage_attempt_consumed=False,full_dependency_closure_or_original_reader_qualified=False)))
'''
with (HERE/'stage_small_evidence_mirror_once.py').open('rb') as f:r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],stdin=f,capture_output=True,text=True,timeout=30)
with (HERE/'evidence-mirror-transport-v2-controls-execution.json').open('x') as out:json.dump(dict(exit=r.returncode,stderr=r.stderr),out,indent=2)
assert r.returncode==0,r.stderr
with (HERE/'evidence-mirror-transport-v2-controls-on112.json').open('x') as out:out.write(r.stdout+'\n')
print(r.stdout)
