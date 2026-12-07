"""Control-source transport only on Mac; storage controls and SHA on112."""
from pathlib import Path
import json,base64,subprocess,shlex
D=Path(__file__).absolute().parent;S=D.parent
remote=r'''
import sys,json,base64,hashlib,ast,copy,tempfile,pathlib,shutil,datetime
p=json.load(sys.stdin);old=base64.b64decode(p['old'],validate=True);new=base64.b64decode(p['new'],validate=True)
assert hashlib.sha256(old).hexdigest()=='d31ba818ad8ebac4512390798d63e9dfc7cac5242c3ec608a7ffa32523644687'
before=b"shutil.copytree(out/'boundary-output',reports/'gc-control-output')";after=b"shutil.copytree(out/'gc-control-output',reports/'gc-control-output')"
assert old.count(before)==1 and old.replace(before,after)==new
compile(new,'gc-only-clearml-bootstrap.py','exec')
told=ast.parse(old);tnew=ast.parse(new);changes=[]
def constants(tree):return [n for n in ast.walk(tree) if isinstance(n,ast.Constant)]
oc,nc=constants(told),constants(tnew);assert len(oc)==len(nc)
for a,b in zip(oc,nc):
 if a.value!=b.value:changes.append((a.value,b.value));b.value=a.value
assert changes==[('boundary-output','gc-control-output')]
assert ast.dump(told,include_attributes=False)==ast.dump(tnew,include_attributes=False)
main_old=next(n for n in told.body if isinstance(n,ast.FunctionDef) and n.name=='main')
main_new=next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=='main')
def storage_if(main):
 return next(n for n in ast.walk(main) if isinstance(n,ast.If) and any(isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='copytree' for c in ast.walk(n)) and 'gc-control-output' in ast.unparse(n.test))
code_old=compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(storage_if(main_old))],type_ignores=[])),'old-copy','exec')
code_new=compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(storage_if(main_new))],type_ignores=[])),'fixed-copy','exec')
with tempfile.TemporaryDirectory(prefix='rbf-GC-report-path-controls-') as td:
 root=pathlib.Path(td);out=root/'out';out.mkdir();reports=root/'reports';reports.mkdir();src=out/'gc-control-output';src.mkdir()
 for i in range(825):
  q=src/('rank%d'% (i%8))/('%04d.json'%i);q.parent.mkdir(exist_ok=True);q.write_bytes(('fixture:%d'%i).encode())
 ns=dict(out=out,reports=reports,shutil=shutil)
 try:exec(code_old,ns)
 except FileNotFoundError:pass
 else:raise AssertionError('Original storage failure not reproduced')
 exec(code_new,ns)
 orig={str(q.relative_to(src)):hashlib.sha256(q.read_bytes()).hexdigest() for q in src.rglob('*') if q.is_file()}
 dst=reports/'gc-control-output';copied={str(q.relative_to(dst)):hashlib.sha256(q.read_bytes()).hexdigest() for q in dst.rglob('*') if q.is_file()};assert orig==copied and len(copied)==825
 try:exec(code_new,ns)
 except FileExistsError:pass
 else:raise AssertionError('Existing destination overwritten')
 shutil.rmtree(reports);reports.mkdir();legacy=out/'boundary-output';legacy.mkdir();(legacy/'wrong.json').write_text('wrong');exec(code_new,ns);assert not (reports/'gc-control-output/wrong.json').exists()
 shutil.rmtree(reports);reports.mkdir();shutil.rmtree(src);exec(code_new,ns);assert not (reports/'gc-control-output').exists()
bh=hashlib.sha256(new).hexdigest();dispatch=base64.b64decode(p['dispatcher'],validate=True).decode()
assert hashlib.sha256(dispatch.encode()).hexdigest()=='ef3009b3c24be5e8f9fcdb96ca06fc1fdbea68e5fd23beabe51a111c6d14b763'
candidate=dispatch.replace("PARENT = '90d926aa64f44cf3b7f683aa5a57a9f2'","PARENT = '8dd3bf0dcf064ac8b9e77606f80fd542'").replace('d31ba818ad8ebac4512390798d63e9dfc7cac5242c3ec608a7ffa32523644687',bh).replace('9adc51cff8ea92a2696cd41c539dd6680e1caad3d0b36e91590d27de68fbcd81','d31ba818ad8ebac4512390798d63e9dfc7cac5242c3ec608a7ffa32523644687').replace('Linux pipeline control once 20261030','Linux pipeline report-path-fix once 20261101')
compile(candidate,'dispatch_gc_control_once.py','exec')
def worker_gate(text):return ast.dump(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name=='worker_gate'),include_attributes=False)
assert worker_gate(dispatch)==worker_gate(candidate)
prep=json.loads(base64.b64decode(p['prep'],validate=True));assert prep['bootstrap']['sha256']==hashlib.sha256(old).hexdigest();prep['bootstrap']=dict(path=p['directory']+'/gc-only-clearml-bootstrap.py',bytes=len(new),sha256=bh)
prep['dispatcher']=dict(path=p['directory']+'/dispatch_gc_control_once.py',bytes=len(candidate.encode()),sha256=hashlib.sha256(candidate.encode()).hexdigest())
proof=dict(at=datetime.datetime.now().astimezone().isoformat(),bootstrap_bytes=len(new),bootstrap_SHA256=bh,dispatcher_SHA256=hashlib.sha256(candidate.encode()).hexdigest(),only_bootstrap_AST_change=['boundary-output','gc-control-output'],all_other_bootstrap_AST_identical=True,original_failure_reproduced=True,all825_fixture_files_copy_SHA_equal=True,existing_destination_rejected=True,wrong_legacy_source_not_used=True,missing_control_source_not_fabricated=True,physical_worker_gate_AST_unchanged=True,original_package_SHA256=prep['asset']['sha256'],new_numeric_or_pipeline_run=False,new_retry_authorized=False,Mac_computation=False)
files={'software-controls-on112.json':(json.dumps(proof,indent=2)+'\n').encode(),'dispatch_gc_control_once.py':candidate.encode(),'held-gc-package-preparation.json':(json.dumps(prep,indent=2)+'\n').encode()}
print(json.dumps(dict(files=[dict(name=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),data=base64.b64encode(b).decode()) for n,b in files.items()])))
'''
payload=dict(old=base64.b64encode((S/'gc-only-clearml-bootstrap.py').read_bytes()).decode(),new=base64.b64encode((D/'gc-only-clearml-bootstrap.py').read_bytes()).decode(),dispatcher=base64.b64encode((S/'dispatch_gc_control_once.py').read_bytes()).decode(),prep=base64.b64encode((S/'held-gc-package-preparation.json').read_bytes()).decode(),directory=str(D))
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(payload),capture_output=True,text=True,timeout=45)
with (D/'preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr,new_retry_authorized=False),f,indent=2)
assert r.returncode==0,r.stderr
d=json.loads(r.stdout)
for row in d['files']:
 mode='wb' if row['name']=='dispatch_gc_control_once.py' else 'xb'
 with (D/row['name']).open(mode) as f:f.write(base64.b64decode(row['data'],validate=True))
print(json.dumps([{k:v for k,v in row.items() if k!='data'} for row in d['files']]))
