"""Local synthetic controls only; never connect to 112 or stage real inputs."""
from pathlib import Path
from datetime import datetime
import ast,hashlib,importlib.util,json,os,subprocess,sys,tempfile
P=Path(__file__).resolve().parent;control=P/'control_isolated_0030_once.py';manifest=P/'candidate-source-stage-manifest.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('control_fixture_import',control);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert 'original1337_0030_isolated_trajectory_full_retry_once' in m.REMOTE
remote_tree=ast.parse(m.REMOTE)
branches=[n for n in ast.walk(remote_tree) if isinstance(n,ast.If) and any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='link' for x in ast.walk(n))]
branch=min(branches,key=lambda n:len(list(ast.walk(n))))
body='\n'.join(ast.unparse(x) for x in branch.body)
old="'/home/lbin/rbf-original1337-first0030-cache-numeric-20261028/sample/sequence-0.compact.sqlite.gz'";assert old in body
assert 'follow_symlinks=False' in body and 'sha(source)' in body and 'sha(dest)' in body and 'before.st_dev' in body
checks=[]
def check(n,fn):fn();checks.append(n)
with tempfile.TemporaryDirectory(prefix='fixture-route-',dir=P) as temp:
 root=Path(temp);src=root/'input.bin';src.write_bytes(b'synthetic-source-only');expected=sha(src)
 def execute(source,dest,expected_sha=expected,expected_size=None,os_mod=os):
  code=body.replace(old,repr(str(source))).replace('os.getuid() == 1000',f'os.getuid() == {os.getuid()}')
  compile(code,'synthetic_hardlink_branch','exec')
  ns={'Path':Path,'root':root,'dest':dest,'spec':{'bytes':src.stat().st_size if expected_size is None else expected_size,'sha256':expected_sha},'sha':sha,'os':os_mod}
  exec(code,ns)
 def success():
  dest=root/'linked';execute(src,dest);assert dest.stat().st_ino==src.stat().st_ino and sha(dest)==expected;dest.unlink();assert sha(src)==expected
 check('sha_checked_hardlink_preserves_source',success)
 def bad_sha():
  dest=root/'bad-sha'
  try:execute(src,dest,expected_sha='bad')
  except AssertionError:pass
  else:raise AssertionError('incorrect SHA accepted')
  assert not dest.exists() and sha(src)==expected
 check('hardlink_wrong_sha_rejected',bad_sha)
 def bad_size():
  dest=root/'bad-size'
  try:execute(src,dest,expected_size=1)
  except AssertionError:pass
  else:raise AssertionError('incorrect size accepted')
  assert not dest.exists()
 check('hardlink_wrong_size_rejected',bad_size)
 def symlink():
  alias=root/'symlink';alias.symlink_to(src);dest=root/'bad-symlink'
  try:execute(alias,dest)
  except AssertionError:pass
  else:raise AssertionError('source symlink accepted')
  assert not dest.exists()
 check('hardlink_source_symlink_rejected',symlink)
 def tamper():
  f=root/'tampered-source';f.write_bytes(src.read_bytes());dest=root/'tampered-dest'
  class Proxy:
   def __getattr__(self,n):return getattr(os,n)
   def link(self,a,b,**kw):os.link(a,b,**kw);Path(a).write_bytes(b'changed-after-link')
  try:execute(f,dest,os_mod=Proxy())
  except AssertionError:pass
  else:raise AssertionError('post-link tamper accepted')
  assert sha(src)==expected
 check('hardlink_postlink_tamper_rejected',tamper)
 base={'approved':True,'direct_human_reply_received':True,'scope':'original1337_0030_isolated_trajectory_full_retry_once','stage_count':1,'source_preflight_count':1,'execution_count':1,'preserve_current_tasks':True,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4],'stage_manifest_SHA':sha(manifest)}
 for label,patch in [('unapproved',{'approved':False}),('not_direct',{'direct_human_reply_received':False}),('wrong_scope',{'scope':'unrelated'}),('wrong_manifest',{'stage_manifest_SHA':'bad'}),('wrong_count',{'execution_count':2}),('wrong_tolerance',{'semantic_ATOL_RTOL':[1e-4,1e-4]})]:
  def reject(label=label,patch=patch):
   auth=root/('auth-'+label+'.json');auth.write_text(json.dumps(dict(base,**patch)));out=root/('out-'+label+'.json')
   r=subprocess.run([sys.executable,str(control),'stage','--output',str(out),'--authorization',str(auth),'--authorization-sha256',sha(auth)],capture_output=True,text=True,timeout=8)
   assert r.returncode!=0 and not out.exists() and not (P/'stage-local-once-request.json').exists(),label
  check('reject_authorization_'+label,reject)
for name in ('stage-local-once-request.json','preflight-local-once-request.json','numeric-local-once-request.json'):
 assert not (P/name).exists()
out=P/'route-guard-synthetic-controls.json';result={'at':datetime.now().astimezone().isoformat(),'checks':checks,'all_checks_passed':True,'control_sha256':sha(control),'manifest_sha256':sha(manifest),'synthetic_only':True,'no_network_or_remote_stage':True,'valid_user_authorization_not_created':True}
with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({'checks':len(checks),'path':str(out),'sha256':sha(out),'no_remote_access':True}))
