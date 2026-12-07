"""No remote calls: actual guards, original helpers and paired coverage contract."""
from pathlib import Path
import ast,datetime,importlib.util,json,subprocess,sys,copy,hashlib
P=Path(__file__).resolve().parent;BASE=P.parent.parent

def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def funcs(s):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
old=funcs((BASE/'boundary-only-clearml-bootstrap.py').read_text());new=funcs((P/'boundary-only-clearml-bootstrap.py').read_text());assert all(new[k]==v for k,v in old.items() if k!='main')
checks=['original runtime download/extract/UUID/resource/memory helper AST unchanged']
d=load('pair_dispatch',P/'dispatch_boundary_once.py');old_d=load('old_dispatch',BASE/'dispatch_boundary_once.py');assert funcs((P/'dispatch_boundary_once.py').read_text())['worker_gate']==funcs((BASE/'dispatch_boundary_once.py').read_text())['worker_gate'];now=datetime.datetime.now(datetime.timezone.utc)
workers=[dict(id=w,last_activity_time=now.isoformat(),task=None,queues=[dict(id=d.Q8 if w==d.WORKER else d.Q4)]) for w in sorted(d.EXPECTED)];d.worker_gate(workers,now);checks.append('exact idle3physicalworker positive')
for name,mutate in [('active_overlap',lambda x:x[0].update(task={'id':'busy'})),('missing_worker',lambda x:x.pop()),('stale',lambda x:x[0].update(last_activity_time='2020-01-01T00:00:00+00:00')),('wrong_queue_consumer',lambda x:x[0].update(queues=[dict(id=d.Q8),dict(id=d.Q4)]))]:
 x=copy.deepcopy(workers);mutate(x)
 try:d.worker_gate(x,now)
 except AssertionError:checks.append(name+' rejected')
 else:raise AssertionError(name)
for filename,flag in [('publish_boundary_package_once.py','--explicit-package-publication-approved'),('dispatch_boundary_once.py','--explicit-CPU-boundary-once-approved')]:
 for optimize,args in [(False,[]),(True,[flag]),(False,[flag])]:
  cmd=[sys.executable]+(['-O'] if optimize else [])+['-B',str(P/filename)]+args;r=subprocess.run(cmd,capture_output=True,text=True)
  assert r.returncode!=0 and not (P/'boundary-publication-once.json').exists() and not (P/'boundary-execution-once.json').exists()
  if not optimize and args:assert 'specific-pair-control-authorization.json' in r.stderr
  checks.append(filename+': '+('optimized rejected' if optimize else ('missing concrete grant rejected' if args else 'missing explicit argument rejected')))
collector=(P/'collect_boundary_outputs.py').read_text();bootstrap=(P/'boundary-only-clearml-bootstrap.py').read_text()
for term in ["pair['passed']", "pair['all_recursive_fingerprints_and_RNG_equal']", "dict(calls=256,complete_batch_calls=192)","pair['source_pins']","not pair['original192worker_memory_qualified']","not pair['OOM_fixed']"]:
 assert term in collector;checks.append('collector requires '+term)
assert "candidate/'run_frozen_and_zero_copy_pair.py'" in bootstrap and 'torch.distributed.run' not in bootstrap;checks.append('64batch CPU-only paired entry, no distributed model launch')
assert (P/'pair-driver-software-controls.json').is_file();ast.parse((P/'boundary-only-clearml-bootstrap.py').read_text(),feature_version=(3,8));checks.append('Python38 runtime entry parse')
(P/'release-guard-software-controls.json').write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),remote_or_model_calls=0,published=False,source_package_sha256=json.loads((P/'boundary-package-preparation.json').read_text())['sha256']),indent=2)+'\n');print(json.dumps(dict(passed=len(checks),remote_calls=0)))
