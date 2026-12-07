"""Synthetic planner/run-command/freeze protocol controls; no model or subprocess."""
from pathlib import Path
import ast,json,hashlib,copy,datetime,math,os,platform,sys,tempfile,time
root=Path(__file__).absolute().parent;source=root/'scan_paper_resources_seed_inputs_repetitions_candidate.py';tree=ast.parse(source.read_bytes())
work=Path(tempfile.mkdtemp(prefix='rbf-scan-routing-controls-'));checks=[]
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(canonical(x));return dict(path=str(p),sha256=sha(p))
class Protocol:
 def __init__(self,**k):self.split=k['split'];self.candidates=k['candidates']
 def require_train(self):
  if self.split!='train':raise ValueError('train required')
class Progress:
 def __init__(self,*a,**k):pass
 def update(self,*a,**k):pass
ns=dict(Path=Path,json=json,hashlib=hashlib,copy=copy,datetime=datetime,math=math,os=os,platform=platform,sys=sys,time=time,canonical=canonical,sha_file=sha,__file__=str(source),ROOT=work,PaperProtocol=Protocol,PAPER='rbf-all-class-top64-v1',SEEDS=(1337,2027,3407),ExperimentProgress=Progress)
functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name!='main'];exec(compile(ast.Module(body=functions,type_ignores=[]),'actual-candidate-functions','exec'),ns)
# Runtime and Python sources are fixture bytes, not executable inference.
for n in ['run_paper.py','evaluate_paper.py']:(work/'tools/event_track_v2x').mkdir(parents=True,exist_ok=True);(work/'tools/event_track_v2x'/n).write_text('# inert source fixture\n')
fixture_source=work/'fixture-source.py';fixture_source.write_text('# hash-only fixture\n');ns['source_files']=lambda gpu=False:[fixture_source]
protocol=dict(dataset='spd',split='train',candidates=ns['PAPER']);inputs={};checkpoints={}
for seed in ns['SEEDS']:
 d=work/f'seed{seed}';inputs[str(seed)]=dict(cache_manifest=save(d/'cache/manifest.json',dict(split='train',fixture=True,synthetic_seed=seed)),schedule=save(d/'events.jsonl',dict(sequence_id=str(seed),synthetic_event=seed)),gt_manifest=save(d/'gt.json',dict(protocol=protocol,fixture=True,synthetic_seed=seed)))
 checkpoints[str(seed)]=save(d/'model/checkpoint.json',dict(seed=seed))
configuration=dict(method='mht',allocation='bound',state=dict(candidate_protocol=ns['PAPER']),limits=dict(max_assignments=64))
spec=dict(protocol=protocol,fixture=True,seeds=list(ns['SEEDS']),objective='HOTA',constraints=dict(state_file_bytes=1000),environment_lock=save(work/'lock.json',dict(synthetic=True)),seed_inputs=inputs,measurement_repetitions=3,candidates=[dict(name='mht4',configuration=save(work/'configuration.json',configuration),checkpoints=checkpoints)])
plan=ns['plan_scan'](spec,work/'plan');assert plan['kind']=='rbf_resource_scan_plan_v3_seed_inputs';assert plan['seed_inputs']==inputs and len(plan['jobs'])==9;checks.append('new planner retains all three seed input tuples and candidates')

assert len({j['id'] for j in plan['jobs']})==9
assert sorted((j['seed'],j['repetition']) for j in plan['jobs'])==[(seed,rep) for seed in ns['SEEDS'] for rep in (1,2,3)];checks.append('all9 unique seed/repeat trial identities materialized')
for value in [None,True,0,1,2,'3']:
 bad=copy.deepcopy(spec);bad['measurement_repetitions']=value
 try:ns['plan_scan'](bad,work/('bad-repeat-'+repr(value)))
 except ValueError:checks.append('reject missing invalid or fewer-than3 repeats '+repr(value))
 else:raise AssertionError('invalid repetitions accepted')
assert ns['plan_kind'](dict(seed_inputs=inputs,GPU_runtime={}))=='rbf_resource_scan_plan_v3_seed_inputs_GPU';checks.append('new GPU plan version is explicit')

for key,value in [('cache_manifest',inputs['1337']['cache_manifest']),('seed_inputs',{'1337':inputs['1337']}),('seed_inputs',dict(inputs,extra=inputs['1337']))]:
 bad=copy.deepcopy(spec);bad[key]=value
 try:ns['plan_scan'](bad,work/('bad-plan-'+str(len(checks))))
 except ValueError:checks.append('planner rejects ambiguous missing or extra seed tuple '+str(len(checks)))
 else:raise AssertionError('bad plan accepted')
for seed in [True,'1337',0]:
 try:ns['inputs_for_seed'](plan,seed)
 except ValueError:checks.append('selector rejects invalid seed '+repr(seed))
 else:raise AssertionError('invalid seed accepted')
# Full original run_scan function executes, but its child-process launcher is intercepted.
commands=[]
def launch(argv,env,stdout_path,stderr_path,timeout,*,job_id,stage):
 commands.append(dict(stage=stage,argv=list(argv),job_id=job_id));dest=Path(argv[argv.index('--output')+1]);dest.mkdir()
 def arg(k):return argv[argv.index(k)+1]
 if stage=='replay':
  cache_sha=arg('--cache-sha256');schedule=Path(arg('--schedule'));events=[json.loads(x) for x in schedule.read_bytes().splitlines() if x.strip()];config=json.loads(Path(arg('--configuration')).read_bytes());cp=json.loads((Path(arg('--checkpoint'))/'checkpoint.json').read_bytes())
  save(dest/'plan.json',dict(configuration=config,cache_sha256=cache_sha,events_sha256=hashlib.sha256(canonical(events)).hexdigest(),model_binding=dict(seed=cp['seed'],checkpoint_sha256=arg('--checkpoint-sha256'))))
  save(dest/'receipt.json',dict(status='software_replay_completed',fixture=True,peak_rss_native_units=1));save(dest/'resources.json',dict(databases={'fixture':dict(file_bytes=5)},latency=dict(p95_seconds=.1),costs={}));(dest/'predictions.jsonl').write_text('{}\n')
 else:
  run=Path(arg('--replay'));gt=arg('--gt-manifest');save(dest/'report.json',dict(protocol=protocol,fixture=True,status='evaluated',metrics=dict(HOTA=.5),input_sha256={str(run/'receipt.json'):sha(run/'receipt.json'),str(run/'predictions.jsonl'):sha(run/'predictions.jsonl'),gt:arg('--gt-sha256')}))
 return 0
ns['run_stage_with_eta']=launch
receipt=ns['run_scan'](work/'plan/plan.json',sha(work/'plan/plan.json'),work/'run',python=sys.executable,evaluator_python=sys.executable)
for job in plan['jobs']:
 seed=job['seed'];want=inputs[str(seed)];replay=next(c['argv'] for c in commands if c['job_id']==job['id'] and c['stage']=='replay');evaluation=next(c['argv'] for c in commands if c['job_id']==job['id'] and c['stage']=='evaluation')
 for flag,key in [('--cache-sha256','cache_manifest'),('--schedule-sha256','schedule')]:assert replay[replay.index(flag)+1]==want[key]['sha256']
 assert evaluation[evaluation.index('--gt-sha256')+1]==want['gt_manifest']['sha256'];assert next(r for r in receipt['jobs'] if r['id']==job['id'])['seed_inputs']==want
 checks.append('actual run command and result bind matching seed '+str(seed))
frozen=ns['freeze_scan'](work/'plan/plan.json',sha(work/'plan/plan.json'),work/'run',sha(work/'run/receipt.json'),work/'freeze');assert frozen['seed_specific_inputs_checked'] and frozen['seed_inputs']==inputs;assert frozen['full_dataset_verified'] is False and frozen['paper_results_verified'] is False;checks.append('freeze validates own input/schedule/GT for every trial without scientific qualification')
# Tamper result binding while re-binding outer receipt SHA: semantic freeze guard must reject.
bad=copy.deepcopy(receipt);bad['jobs'][0]['seed_inputs']=inputs['2027'];badpath=work/'run/receipt.json';original=badpath.read_bytes();save(badpath,bad)
try:ns['freeze_scan'](work/'plan/plan.json',sha(work/'plan/plan.json'),work/'run',sha(badpath),work/'bad-freeze')
except ValueError as e:assert 'per-seed inputs' in str(e);checks.append('freeze rejects wrong seed tuple even with newly supplied receipt hash')
else:raise AssertionError('wrong seed result accepted')
badpath.write_bytes(original)
# Rebind altered recorded cache/events/GT files and hashes to test semantic guards, not just byte hashes.
for key in ['cache','events','GT']:
 original_receipt=copy.deepcopy(receipt);first=original_receipt['jobs'][0];run=work/'run'/plan['jobs'][0]['id'];target=run/('replay/plan.json' if key!='GT' else 'evaluation/report.json');saved=target.read_bytes();j=json.loads(saved)
 if key=='cache':j['cache_sha256']=inputs['2027']['cache_manifest']['sha256']
 elif key=='events':j['events_sha256']='0'*64
 else:j['input_sha256'][inputs['1337']['gt_manifest']['path']]='0'*64
 save(target,j);first['files'][str(target.relative_to(run))]=sha(target);save(badpath,original_receipt)
 try:ns['freeze_scan'](work/'plan/plan.json',sha(work/'plan/plan.json'),work/'run',sha(badpath),work/('bad-freeze-'+key))
 except ValueError as e:assert 'expected inputs' in str(e);checks.append('freeze rejects rehashed cross-seed '+key)
 else:raise AssertionError('changed trial input accepted')
 target.write_bytes(saved);badpath.write_bytes(original)

plan_path=work/'plan/plan.json';saved_plan=plan_path.read_bytes();rebound_plan=copy.deepcopy(plan);rebound_plan['jobs'][1]['repetition']=1;save(plan_path,rebound_plan)
rebound_receipt=copy.deepcopy(receipt);rebound_receipt['jobs'][1]['repetition']=1;rebound_receipt['plan_sha256']=sha(plan_path);save(badpath,rebound_receipt)
try:ns['freeze_scan'](plan_path,sha(plan_path),work/'run',sha(badpath),work/'bad-repeat-freeze')
except ValueError as e:assert 'duplicated seed/repetition' in str(e);checks.append('freeze rejects duplicate repeat even with all outer plan and receipt SHA rebound')
else:raise AssertionError('duplicated repetition accepted')
plan_path.write_bytes(saved_plan);badpath.write_bytes(original)

# Legacy common-input path still plans/runs/freezes with the original kinds and without new fields.
legacy=copy.deepcopy(spec);legacy.pop('seed_inputs');legacy.pop('measurement_repetitions');legacy.update(inputs['1337']);oldplan=ns['plan_scan'](legacy,work/'legacy-plan');assert oldplan['kind']=='rbf_resource_scan_plan_v1' and 'seed_inputs' not in oldplan
oldreceipt=ns['run_scan'](work/'legacy-plan/plan.json',sha(work/'legacy-plan/plan.json'),work/'legacy-run',python=sys.executable,evaluator_python=sys.executable)
oldfreeze=ns['freeze_scan'](work/'legacy-plan/plan.json',sha(work/'legacy-plan/plan.json'),work/'legacy-run',sha(work/'legacy-run/receipt.json'),work/'legacy-freeze');assert 'seed_inputs' not in oldfreeze;checks.append('legacy common input plan command freeze path preserved')
result=dict(checks=checks,count=len(checks),source_SHA256=sha(source),fixture_root=str(work),full_candidate_plan_run_command_freeze_functions_tested=True,real_subprocesses_started=0,real_models_or_inference_or_GT_executed=False,scientific_or_resource_acceptance=False,protocol_and_child_launcher_are_explicit_fixture_stubs=True)
(root/'routing-repeat-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
