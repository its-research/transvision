"""Stage source only and import the candidate in the original Linux image.
No models, checkpoints, databases, schedules, GT or experiments are supplied.
"""
from pathlib import Path
import base64,json,subprocess,shlex
H=Path(__file__).absolute().parent;W=H.parents[3]
files={str(q.relative_to(W)):q for q in (W/'transvision/models/event_track_v2x').glob('*.py')}
for name in ['transvision/__init__.py','transvision/register.py','transvision/version.py','transvision/models/__init__.py','tools/event_track_v2x/persistent_mht_tracking.py','tools/event_track_v2x/run_paper.py','tools/event_track_v2x/evaluate_paper.py']:
 files[name]=W/name
files['tools/event_track_v2x/scan_paper_resources_seed_inputs_repetitions_candidate.py']=H/'scan_paper_resources_seed_inputs_repetitions_candidate.py'
REMOTE=r'''
from pathlib import Path
import sys,json,base64,hashlib,subprocess,datetime,shutil
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-seed-resource-scan-real-module-preflight-20261102');root.mkdir(exist_ok=False);project=root/'project';project.mkdir();rows=[]
# Admission thresholds are for this small import-only probe; no CPU/RAM/thread caps.
info={k:v.strip() for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())};assert int(info['MemAvailable'].split()[0])>2*1024**2 and shutil.disk_usage(root).free>1024**3
for name,raw in p.items():
 rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts and rel.suffix=='.py'
 b=base64.b64decode(raw,validate=True);q=project/rel;q.parent.mkdir(parents=True,exist_ok=True)
 with q.open('xb') as f:f.write(b)
 compile(b,name,'exec');rows.append(dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
assert next(x['sha256'] for x in rows if x['name'].endswith('scan_paper_resources_seed_inputs_repetitions_candidate.py'))=='4b9a2b8355d4e443ac6ff2539ad48d20c386b59c5bd239d9e6b661518f63a1f6'
(root/'source-manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
code="""
import sys,importlib.util,json,platform,sqlite3
from pathlib import Path
sys.path.insert(0,'/project');path=Path('/project/tools/event_track_v2x/scan_paper_resources_seed_inputs_repetitions_candidate.py')
spec=importlib.util.spec_from_file_location('real_seed_scan_candidate',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
assert module.ROOT==Path('/project')
proto=module.PaperProtocol('spd','train');proto.require_train()
assert module.repeat_ids(dict(seed_inputs={},measurement_repetitions=3))==(1,2,3)
assert module.plan_kind(dict(seed_inputs={}))=='rbf_resource_scan_plan_v3_seed_inputs'
print(json.dumps(dict(candidate_module_imported_from=str(path),actual_ROOT=str(module.ROOT),real_project_and_paper_protocol_imported=True,Python=platform.python_version(),NumPy=sys.modules['numpy'].__version__,SQLite=sqlite3.sqlite_version,Torch_if_imported=getattr(sys.modules.get('torch'),'__version__',None),actual_checkpoint_or_model_or_data_supplied=False,model_forward_or_events_or_metrics_executed=False,GPU_math_executed=False,actual_operator_execution_tested=False,full_runtime_or_scientific_acceptance=False)))
"""
started=datetime.datetime.now().astimezone().isoformat();cmd=['docker','run','--name','rbf-seed-resource-scan-real-module-preflight-20261102','--gpus','all','--read-only','--mount','type=bind,src='+str(project)+',dst=/project,readonly','--entrypoint','python','sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb','-B','-c',code]
r=subprocess.run(cmd,capture_output=True,text=True);report=dict(started=started,ended=datetime.datetime.now().astimezone().isoformat(),exit=r.returncode,stdout=r.stdout,stderr=r.stderr,source_files=len(rows),source_bytes=sum(x['bytes'] for x in rows),image=cmd[-4],no_new_CPU_RAM_threads_or_affinity_limits=True,no_GPU_mask_added=True,live_tasks_modified=False,model_or_replay_attempt_used=False,automatic_retry=False)
(root/'execution.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
'''
payload={n:base64.b64encode(q.read_bytes()).decode() for n,q in files.items()}
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps(payload),capture_output=True,text=True)
(H/'real-module-transport-execution.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
report=json.loads(r.stdout);(H/'real-module-preflight-execution.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));
if report['exit']!=0:raise SystemExit(report['exit'])
