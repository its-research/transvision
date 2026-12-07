"""Offline real guard calls and report mutations; never import ClearML or run models."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json,subprocess,sys,tarfile
P=Path(__file__).resolve().parent;OLD=P.parent.parent/'zero-copy-batch-digest-candidate-20261030/linux-pair-control'
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
checks=[]
def ok(name,fn,reject=False):
 try:fn()
 except (AssertionError,ValueError,KeyError,TypeError):
  if not reject:raise
 else:
  if reject:raise AssertionError('accepted bad evidence: '+name)
 checks.append(name)
def funcs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
prior=funcs(OLD/'boundary-only-clearml-bootstrap.py');current=funcs(P/'boundary-only-clearml-bootstrap.py')
assert all(current[k]==v for k,v in prior.items() if k!='main');checks.append('original download extraction UUID resource and memory helpers AST unchanged')
d=load('fused_dispatch',P/'dispatch_boundary_once.py');assert funcs(P/'dispatch_boundary_once.py')['worker_gate']==funcs(OLD/'dispatch_boundary_once.py')['worker_gate'];now=datetime.datetime.now(datetime.timezone.utc)
workers=[dict(id=w,last_activity_time=now.isoformat(),task=None,queues=[dict(id=d.Q8 if w==d.WORKER else d.Q4)]) for w in sorted(d.EXPECTED)]
ok('three idle overlapping worker views exact positive',lambda:d.worker_gate(workers,now))
for name,mutate in [('busy physical overlap',lambda x:x[0].update(task={'id':'busy'})),('missing worker',lambda x:x.pop()),('stale worker',lambda x:x[0].update(last_activity_time='2020-01-01T00:00:00Z')),('unexpected queue consumer',lambda x:x[0].update(queues=[dict(id=d.Q8),dict(id=d.Q4)]))]:
 bad=copy.deepcopy(workers);mutate(bad);ok(name,lambda:d.worker_gate(bad,now),True)
for name,flag in [('publish_boundary_package_once.py','--explicit-package-publication-approved'),('dispatch_boundary_once.py','--explicit-CPU-boundary-once-approved')]:
 for opt,args in [(False,[]),(True,[flag]),(False,[flag])]:
  cmd=[sys.executable]+(['-O'] if opt else [])+['-B',str(P/name)]+args;r=subprocess.run(cmd,capture_output=True,text=True)
  assert r.returncode!=0
  if not opt and args:assert 'specific-pair-control-authorization.json' in r.stderr
  checks.append(name+': '+('optimized mode rejected' if opt else ('missing concrete grant rejected' if args else 'missing explicit flag rejected')))
assert not (P/'boundary-publication-once.json').exists() and not (P/'boundary-execution-once.json').exists()
# Actual driver and independent collection validator receive synthetic report fixtures.
entry=load('fused_pair',P/'run_frozen_and_fused_prefix_pair.py');val=load('fused_collector_pair',P/'validate_complete_pipeline_pair.py')
original_report=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-zero-copy-Linux-pair-collection-20261030T1705/boundary-output/boundary-result.json')
base=json.loads(original_report.read_bytes());base['entry_sha256']='365c31f2f514505f466f9f888ac28039f3f2f39404cb9ad4e953f6c8db23d953'
for row in base['records']:row['post_pipeline_rng_sha256']='0'*64
candidate=copy.deepcopy(base);candidate['entry_sha256']='dcbdce55ee5e1929eec304566b1e752ae0c1f4b2a25089438a275b8e0c3ab40d'
phases=dict(baseline=base,candidate=candidate);lines={k:copy.deepcopy(v['records']) for k,v in phases.items()};hashes=dict(baseline='a'*64,candidate='b'*64)
pair=dict(passed=True,all_original_vs_fused_pipeline_batches_and_rng_equal=True,coverage=dict(unique_batches=64,unique_samples=384,pipeline_batches_executed=128,pipeline_samples_processed=768,post_pipeline_rng_comparisons=64,complete_batch_comparisons=64),fingerprint_comparisons=dict(calls=256,complete_batch_calls=192),guarded_original_prefix_bindings=16,serial_order=['baseline','candidate'],shared_cache_timing_not_formal_same_resource=True,model_step_run=False,original192worker_memory_qualified=False,OOM_fixed=False,full_training_admitted=False,baseline_report_sha256=hashes['baseline'],candidate_report_sha256=hashes['candidate'],baseline_entry_sha256=base['entry_sha256'],candidate_entry_sha256=candidate['entry_sha256'])
ok('actual pair driver full64 grid positive',lambda:entry.exact_rows(base['records'],candidate['records']))
ok('independent pair collector positive64grid and128executions',lambda:val.validate_pair(pair,phases,lines,hashes))
for field,value in [('batch_sha256','f'*64),('request_sha256','e'*64),('post_pipeline_rng_sha256','d'*64),('image_shape',[6,1,3,545,960]),('codec','bad'),('wire_bytes',-1)]:
 bad=copy.deepcopy(candidate['records']);bad[0][field]=value;ok('driver rejects '+field,lambda:entry.exact_rows(base['records'],bad),True)
 badph=copy.deepcopy(phases);badlines=copy.deepcopy(lines);badph['candidate']['records'][0][field]=value;badlines['candidate'][0][field]=value
 ok('independent collector rejects '+field,lambda:val.validate_pair(pair,badph,badlines,hashes),True)
for name,mutate in [('missing batch',lambda p:p['candidate']['records'].pop()),('duplicate batch',lambda p:p['candidate']['records'].__setitem__(1,copy.deepcopy(p['candidate']['records'][0]))),('wrong entry',lambda p:p['baseline'].update(entry_sha256='0'*64)),('wrong runtime',lambda p:p['candidate']['runtime'].update(torch='2.6.0')),('wrong source manifest',lambda p:p['candidate']['source_admission'].update(input_manifest_sha256='0'*64))]:
 bad=copy.deepcopy(phases);mutate(bad);badlines={k:copy.deepcopy(v['records']) for k,v in bad.items()};ok('independent collector '+name,lambda:val.validate_pair(pair,bad,badlines,hashes),True)
for key,value in [('guarded_original_prefix_bindings',15),('OOM_fixed',True),('model_step_run',True),('shared_cache_timing_not_formal_same_resource',False)]:
 bad=copy.deepcopy(pair);bad[key]=value;ok('collector refuses '+key,lambda:val.validate_pair(bad,phases,lines,hashes),True)
prep=json.loads((P/'boundary-package-preparation.json').read_text());pack=Path(prep['package'])
assert hashlib.sha256(pack.read_bytes()).hexdigest()==prep['sha256'] and pack.stat().st_size==prep['bytes']
with tarfile.open(pack) as t:
 for m in t:
  data=t.extractfile(m).read();assert len(data)==prep['members'][m.name]['bytes'] and hashlib.sha256(data).hexdigest()==prep['members'][m.name]['sha256']
checks.append('exact tar and all7member bytes SHA readback')
for n in prep['members']:
 if n.endswith('.py'):ast.parse((P/n).read_text(),feature_version=(3,8))
ast.parse((P/'boundary-only-clearml-bootstrap.py').read_text(),feature_version=(3,8));checks.append('all runtime source Python38 parse')
assert 'torch.distributed.run' not in (P/'boundary-only-clearml-bootstrap.py').read_text();checks.append('no distributed model launch in CPU bootstrap')
(P/'release-and-independent-pair-software-controls.json').write_text(json.dumps(dict(at=now.isoformat(),checks=checks,passed=len(checks),fixture_kind='synthetic full-grid reports derived from prior qualified report schema; placeholder RNG is test-only not scientific evidence',package_sha256=prep['sha256'],remote_calls=0,published=False,Linux_fused_pipeline_executed=False,original192worker_memory_qualified=False,OOM_fixed=False),indent=2)+'\n');print(json.dumps(dict(passed=len(checks),remote_calls=0,package_sha256=prep['sha256'])))
