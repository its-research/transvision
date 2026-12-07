from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent;P=H.parent
CODE=r'''
from pathlib import Path
import sys,json,base64,ast,hashlib,shutil,subprocess,datetime
p=json.load(sys.stdin);root=Path('/home/lbin/rbf0035-index18-real-namespace-preflight-20261102');root.mkdir(exist_ok=False);B=Path('/Volumes/Data/test/recover-before-fuse');rel=Path('local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029')
old=json.loads(subprocess.check_output(['docker','inspect','rbf0025-canonical-index-execute-index-once-20261102'],text=True))[0];assert old['State']['Status']=='exited' and old['State']['ExitCode']==0 and len(old['Mounts'])==5
assert old['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
namespace=root/'mirror';oldbase=next(Path(m['Source']) for m in old['Mounts'] if m['Destination']==str(B));shutil.copytree(oldbase,namespace,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'));assert not any(q.is_symlink() for q in namespace.rglob('*'))
inside=namespace/rel
for name,pin in [('checked_prior_and_canonical0035_index_adapter.py','6f6fb67849e8ebda76d1516c359ad1d69876db1f175ca59b24a6866956ea0460'),('0035-first-single-pass-preparation-20261102/join0035_canonical_source_receipt_remote.py','a44efdd82407c4ec3265e548f52142b2979f2aa5cd29376b4401d3eb810eaee1')]:
 b=base64.b64decode(p[name],validate=True);assert hashlib.sha256(b).hexdigest()==pin;q=inside/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_bytes(b)
out=root/'output';out.mkdir();canonical=Path('/home/lbin/rbf0035-canonical-source-gate-preparation-20261102');extra=[(canonical,B/rel/'0035-canonical-final-join-20261102',True),(Path('/home/lbin/rbf-original1337-first0035-cache-numeric-20261031'),B/'teacher1337-first0035-terminal-collection-20261102/readback',True),(out,B/rel/'0035-index-join-on112-20261102',False)]
for _,dest,_ in extra:(namespace/dest.relative_to(B)).mkdir(parents=True,exist_ok=True)
source=base64.b64decode(p['controller'],validate=True);assert hashlib.sha256(source).hexdigest()=='6a21960f543f3900d6668275f9e6b8ec9aef057ff3a6c62e5cea10e8a59d5313'
tree=ast.parse(source);remote=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REMOTE' for t in n.targets));command_fn=next(n for n in ast.parse(remote).body if isinstance(n,ast.FunctionDef) and n.name=='command');scope=dict(old=old,B=B,namespace=namespace,extra=extra);exec(compile(ast.Module(body=[command_fn],type_ignores=[]),'actual-controller-mount-function','exec'),scope)
code="""
from pathlib import Path
import sys,json,hashlib
P=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029');sys.path.insert(0,str(P))
import checked_prior_and_canonical0035_index_adapter as m
assert m.sha(Path(m.__file__))=='6f6fb67849e8ebda76d1516c359ad1d69876db1f175ca59b24a6866956ea0460'
o=m.load_original();prior=o.checked_prior(m.PRIOR,m.PRIOR_SHA);assert prior['full_scoped_qualified_sequences']==17 and prior['full_scoped_qualified_events']==2228 and prior['factor_qualified_rows']==54627
m.adapted_join(o);assert m.PROOF_SHA is None
assert not (m.OUT/'original1337-eighteen-targets-eighteen-factors-current-source-join-20261102.json').exists()
print(json.dumps(dict(real_namespace_and_actual_command_mounts_passed=True,original_checked_prior_unmodified_passed=True,current17_preserved=True,original_index_AST_reverse_check_passed=True,final0035_not_assumed_qualified=True,actual_index_written=False,model_or_oracle_or_database_body_read=False)))
"""
r=subprocess.run(scope['command']('rbf0035-index18-real-namespace-preflight-20261102',True)+[code],capture_output=True,text=True);v=dict(at=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,automatic_retry=False);(root/'execution.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
'''
payload={n:base64.b64encode((P/n).read_bytes()).decode() for n in ['checked_prior_and_canonical0035_index_adapter.py','0035-first-single-pass-preparation-20261102/join0035_canonical_source_receipt_remote.py']};payload['controller']=base64.b64encode((H/'control_index18_after_final_join_once.py').read_bytes()).decode()
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(CODE)],input=json.dumps(payload),text=True,capture_output=True)
(H/'index18-real-namespace-transport.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr;value=json.loads(r.stdout);(H/'index18-real-namespace-preflight.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value));assert value['exit']==0,value['stderr']
