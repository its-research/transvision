"""Transport source only on Mac; derive and test physical routing on112."""
from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent
C=Path('/Volumes/Data/test/recover-before-fuse/forest2027-a100-gpu0-3-20261023/gpu-candidate/prefix-hybrid-112-unrestricted-20261024/full46-integration-preparation/per-filesystem-storage-optimization-20261026')
P=H.parent
REMOTE=r"""
import sys,json,base64,hashlib,ast,datetime,copy,uuid
from pathlib import Path
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-mainforest-physical-disjoint-routing-20261102');root.mkdir(exist_ok=False)
sources={n:base64.b64decode(v,validate=True).decode() for n,v in p['sources'].items()}
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
pins={'bootstrap':'971c5f8069c5def1a323fb248aedda476584a019c7b2902c219baa86f5e76884','dispatch':'956070ad52f157eccfa7c648c2c6a16c3499241e662da2c2288bcd9d40267136','collector':'18c03c07bd52a9890976bf53cfeafe89f0847fe56444477da947b7b0ecd541eb','verifier':'96d4778d138f3ddbd09711b8479767e6a42f90db3c7a51d13f83e2e02672b1d6'}
for n,s in sources.items():assert sha(s)==pins[n],n
guard='''def validate_worker_ownership(workers,now,selected=None,task_id=None):
 assert (selected is None)==(task_id is None)
 if selected is not None:assert selected in A100_GROUPS and task_id
 expected=set(A100_GROUPS)|{A100_EIGHT};seen=set();observed=[];idle=[]
 assert len(A100_GROUPS)==2
 sets=[{canonical(x) for x in group} for group in A100_GROUPS.values()]
 assert all(len(x)==4 for x in sets) and not sets[0].intersection(sets[1])
 for row in workers:
  worker=row['id'];queues={q['id'] for q in row.get('queues',[])}
  if A100_QUEUE in queues:assert worker in A100_GROUPS,'unsupported shared-queue consumer'
  if not worker.startswith('10.100.34.18-A100:gpu'):continue
  assert worker in expected and worker not in seen,'unknown or duplicate A100 worker'
  age=(now-datetime.datetime.fromisoformat(row['last_activity_time'])).total_seconds()
  assert 0<=age<120,'stale worker observation'
  if worker in A100_GROUPS:assert A100_QUEUE in queues,'four-GPU queue binding changed'
  active=row.get('task');active=active.get('id') if isinstance(active,dict) else active
  if worker==A100_EIGHT:assert not active,'eight-GPU task overlaps both four-GPU groups'
  elif worker==selected:assert active==task_id,'claimant task differs'
  elif not active:idle.append(worker)
  seen.add(worker);observed.append(dict(worker=worker,task=active))
 assert seen==expected,'missing A100 worker evidence'
 if selected is None:assert idle,'no idle four-GPU group'
 return observed
'''
def replace_function(source,name,new):
 lines=source.splitlines(keepends=True);node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
 return ''.join(lines[:node.lineno-1])+new+''.join(lines[node.end_lineno:])
boot=replace_function(sources['bootstrap'],'validate_worker_ownership',guard)
def functions(s):return {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(s).body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))}
a,b=functions(sources['bootstrap']),functions(boot);assert set(a)==set(b) and [k for k in a if a[k]!=b[k]]==['validate_worker_ownership']
# Full-source equality after replacing the one function proves unchanged module constants and other statements too.
assert ast.dump(ast.parse(replace_function(boot,'validate_worker_ownership',ast.get_source_segment(sources['bootstrap'],next(x for x in ast.parse(sources['bootstrap']).body if isinstance(x,ast.FunctionDef) and x.name=='validate_worker_ownership'))+'\n')),include_attributes=False)==ast.dump(ast.parse(sources['bootstrap']),include_attributes=False)
verifier=sources['verifier'].replace("assert observed[selected]==task_id and not observed[reserved] and not observed[eight]","assert observed[selected]==task_id and not observed[eight]")
assert verifier!=sources['verifier'];va,vb=functions(sources['verifier']),functions(verifier);assert [k for k in va if va[k]!=vb[k]]==['validate_collected_worker']
bootname='split-bootstrap-disjoint-four-20261102.py';vername='verify_split_disjoint_four_full46_scope_20261102.py'
dispatch=sources['dispatch'].replace('split-bootstrap-either-four-20261029.py',bootname).replace(pins['bootstrap'],sha(boot))
collector=sources['collector'].replace('split-bootstrap-either-four-20261029.py',bootname).replace(pins['bootstrap'],sha(boot)).replace('verify_split_either_four_full46_scope_20261029',vername[:-3]).replace(pins['verifier'],sha(verifier))
assert dispatch.replace(bootname,'split-bootstrap-either-four-20261029.py').replace(sha(boot),pins['bootstrap'])==sources['dispatch']
assert collector.replace(bootname,'split-bootstrap-either-four-20261029.py').replace(sha(boot),pins['bootstrap']).replace(vername[:-3],'verify_split_either_four_full46_scope_20261029').replace(sha(verifier),pins['verifier'])==sources['collector']
env={'datetime':datetime,'uuid':uuid}
for x in ast.parse(boot).body:
 if isinstance(x,ast.Assign) and any(isinstance(n,ast.Name) and n.id in ['A100_GROUPS','A100_QUEUE','A100_EIGHT'] for n in x.targets):exec(compile(ast.Module(body=[x],type_ignores=[]),'<constants>','exec'),env)
 if isinstance(x,ast.FunctionDef) and x.name in ['canonical','validate_worker_ownership']:exec(compile(ast.Module(body=[x],type_ignores=[]),'<routing>','exec'),env)
now=datetime.datetime.now(datetime.timezone.utc);front,rear=sorted(env['A100_GROUPS']);eight=env['A100_EIGHT'];Q=env['A100_QUEUE']
def rows(f=None,r=None,e=None):return [dict(id=k,task=({'id':v} if v else None),last_activity_time=now.isoformat(),queues=[dict(id=Q)] if k!=eight else []) for k,v in [(front,f),(rear,r),(eight,e)]]
checks=[]
def test(name,r,selected=None,tid=None,ok=False):
 try:env['validate_worker_ownership'](r,now,selected,tid)
 except AssertionError:assert not ok,name
 else:assert ok,name
 checks.append(dict(name=name,expected_pass=ok))
test('both idle',rows(),ok=True);test('front idle rear busy',rows(r='preserved-rear'),ok=True);test('rear idle front busy',rows(f='preserved-front'),ok=True)
test('front claimant rear busy',rows(f='new',r='preserved'),front,'new',True);test('rear claimant front busy',rows(f='preserved',r='new'),rear,'new',True)
test('both busy before dispatch',rows('x','y'));test('eight active with aliases idle',rows(e='x'));test('claimant plus eight overlap',rows('new',None,'x'),front,'new')
test('wrong claimant',rows('wrong','x'),front,'new');test('missing worker',rows()[:-1]);test('duplicate worker',rows()+[rows()[0]])
r=rows();r[0]['last_activity_time']=(now-datetime.timedelta(seconds=121)).isoformat();test('stale',r)
r=rows();r[0]['last_activity_time']=(now+datetime.timedelta(seconds=1)).isoformat();test('future heartbeat',r)
r=rows();r[0]['queues']=[];test('wrong queue',r)
r=rows()+[dict(id='unsupported-worker',queues=[dict(id=Q)])];test('unsupported queue consumer',r)
r=rows()+[dict(id='10.100.34.18-A100:gpu9',queues=[])];test('unknown A100 worker',r)
original=copy.deepcopy(env['A100_GROUPS']);env['A100_GROUPS'][rear]=env['A100_GROUPS'][front];test('UUID overlap rejected',rows());env['A100_GROUPS']=original
venv={'uuid':uuid}
for x in ast.parse(verifier).body:
 if isinstance(x,ast.Assign) and any(isinstance(n,ast.Name) and n.id in ['GPU_IDS','TEACHER_GPU_IDS'] for n in x.targets):exec(compile(ast.Module(body=[x],type_ignores=[]),'<collector constants>','exec'),venv)
 if isinstance(x,ast.FunctionDef) and x.name in ['canonical','validate_collected_worker']:exec(compile(ast.Module(body=[x],type_ignores=[]),'<collected route>','exec'),venv)
for selected,opposite in [(front,rear),(rear,front)]:
 result=dict(selected_worker=selected,reserved_A100_worker=opposite,legacy_teacher_reserved_field_role='opposite_A100_group_reservation_not_current_teacher_binding',reserved_A100_physical_UUIDs=env['A100_GROUPS'][opposite],observed_A100_workers=[dict(worker=k,task=('new' if k==selected else 'preserved' if k==opposite else None)) for k in [front,rear,eight]])
 venv['validate_collected_worker']('new',result);checks.append(dict(name='collected disjoint '+selected,expected_pass=True))
 for key in ['selected','eight','reserved_UUID']:
  changed=copy.deepcopy(result)
  if key=='reserved_UUID':changed['reserved_A100_physical_UUIDs']=env['A100_GROUPS'][selected]
  else:next(r for r in changed['observed_A100_workers'] if r['worker']==(selected if key=='selected' else eight))['task']='wrong'
  try:venv['validate_collected_worker']('new',changed)
  except AssertionError:pass
  else:raise AssertionError('collected mutation accepted '+key)
  checks.append(dict(name='collected rejects '+key+' '+selected,expected_pass=False))
files={bootname:boot,'dispatch_split_disjoint_remote_SHA_once_20261102.py':dispatch,'collect_split_disjoint_four_outputs_20261102.py':collector,vername:verifier}
for n,s in files.items():compile(s,n,'exec');(root/n).write_text(s)
proof=dict(at=now.isoformat(),original_pins=pins,files=[dict(name=n,bytes=len(s.encode()),sha256=sha(s)) for n,s in files.items()],routing_controls=checks,control_count=len(checks),all_other_bootstrap_AST_identical=True,all_other_verifier_functions_AST_identical=True,dispatch_only_source_path_and_pin_changed=True,collector_only_source_path_and_pin_changed=True,original_once_lock_and_marker_retained=True,original_all_resource_and_numeric_gates_retained=True,actual_dispatch_executed=False,live_tasks_modified=False,authority_basis='Existing human instruction: mainforest2027 on an idle non-overlapping A100 four-GPU group; no new numerical retry or package publication count',Mac_computation=False)
(root/'preparation.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(dict(proof=proof,files={n:base64.b64encode(s.encode()).decode() for n,s in files.items()})))
"""
paths={'bootstrap':C/'split-bootstrap-either-four-20261029.py','dispatch':P/'dispatch_mainforest_split_remote_SHA_candidate.py','collector':C/'collect_split_either_four_outputs_20261029.py','verifier':C/'verify_split_either_four_full46_scope_20261029.py'}
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],input=json.dumps({'sources':{n:base64.b64encode(f.read_bytes()).decode() for n,f in paths.items()}}),text=True,capture_output=True)
with (H/'preparation-execution.json').open('x') as f:json.dump(dict(exit=r.returncode,stderr=r.stderr),f,indent=2)
assert r.returncode==0,r.stderr
v=json.loads(r.stdout)
for n,b in v['files'].items():
 with (C/n).open('xb') as f:f.write(base64.b64decode(b,validate=True))
with (H/'preparation-on112.json').open('x') as f:json.dump(v['proof'],f,indent=2)
print(json.dumps(v['proof']))
