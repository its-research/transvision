"""Check the sole owned-directory insertion; actual collector never runs."""
from pathlib import Path
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,ast,copy,tempfile,subprocess,datetime
p=json.load(sys.stdin);old=base64.b64decode(p['old'],validate=True);new=base64.b64decode(p['new'],validate=True);assert hashlib.sha256(old).hexdigest()=='b0acaa650498c40791474bc631142fe9dba55fcaafea6f44b6dc5560398c37ab'
a,b=ast.parse(old),ast.parse(new)
def assignment(t):return next(n for n in t.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='REMOTE' for x in n.targets))
sa,sb=assignment(a),assignment(b);ta,tb=ast.parse(sa.value.value),ast.parse(sb.value.value)
i=next(i for i,n in enumerate(tb.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='anchor' for x in n.targets));fragment=copy.deepcopy(tb.body[i:i+3]);restored=copy.deepcopy(tb);del restored.body[i:i+3];assert ast.dump(restored,include_attributes=False)==ast.dump(ta,include_attributes=False)
outer=copy.deepcopy(b);assignment(outer).value=copy.deepcopy(sa.value);assert ast.dump(outer,include_attributes=False)==ast.dump(a,include_attributes=False);compile(new,'updated-controller','exec');compile(sb.value.value,'updated-remote','exec')
controls=['only three owned-anchor statements inserted; whole remaining remote AST unchanged','whole Mac API/status/once/transport controller AST unchanged','controller and remote compile with assertions intact']
root=Path(tempfile.mkdtemp(prefix='rbf-original-collector-child-anchor-control-'));program=compile(ast.Module(body=fragment,type_ignores=[]),'exact-owned-anchor-block','exec')
def run(q):exec(program,dict(root=q))
case=root/'fresh';case.mkdir();(case/'source.txt').write_text('unchanged frozen source sentinel');run(case);assert (case/'terminal-collection-output').is_dir();controls.append('absent owned mount anchor prepared')
run(case);assert not list((case/'terminal-collection-output').iterdir());controls.append('existing empty owned anchor accepted')
for kind in ('file','nonempty','symlink','dangling'):
 q=root/kind;q.mkdir();anchor=q/'terminal-collection-output'
 if kind=='file':anchor.write_text('preserve')
 elif kind=='nonempty':anchor.mkdir();(anchor/'retained.txt').write_text('preserve')
 elif kind=='symlink':anchor.symlink_to(case/'terminal-collection-output')
 else:anchor.symlink_to(q/'absent-target')
 try:run(q)
 except (AssertionError,FileExistsError):controls.append('unsafe pre-existing '+kind+' rejected without deletion')
 else:raise AssertionError('unsafe anchor accepted '+kind)
out=root/'actual-child-output';out.mkdir();image='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb';cmd=['docker','run','--name','rbf-collector-child-anchor-synthetic-'+datetime.datetime.now().strftime('%Y%m%d%H%M%S'),'--read-only','--network','none','--mount','type=bind,src='+str(case)+',dst=/Volumes/Data/test/recover-before-fuse,readonly','--mount','type=bind,src='+str(out)+',dst=/Volumes/Data/test/recover-before-fuse/terminal-collection-output','--entrypoint','python',image,'-B','-c',"from pathlib import Path;Path('/Volumes/Data/test/recover-before-fuse/terminal-collection-output/proof.txt').write_text('synthetic only')"]
r=subprocess.run(cmd,capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr;assert (out/'proof.txt').read_text()=='synthetic only' and (case/'source.txt').read_text()=='unchanged frozen source sentinel';controls.append('same frozen image readonly parent plus precreated child mount writes only synthetic output')
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),source_bytes=len(new),source_sha256=hashlib.sha256(new).hexdigest(),original_controller_sha256=hashlib.sha256(old).hexdigest(),controls_passed=len(controls),controls=controls,synthetic_root=str(root),original_frozen_collector_sha256='8776382c61364d71d55ce2691f43ef7ae07bc3120c0882edc54d8f22a7fc124a',actual_final_collector_executed=False,real_failed_namespace_preflight_retried=False,model_or_numeric_oracle_executed=False)))
'''
payload={k:base64.b64encode((D/name).read_bytes()).decode() for k,name in [('old','collect_original_on112_before_child_mount_anchor.py'),('new','collect_original_on112_once.py')]}
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps(payload),text=True,capture_output=True,timeout=60)
with (D/'collector-child-anchor-control-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stdout=r.stdout,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
with (D/'collector-child-anchor-controls-on112.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
