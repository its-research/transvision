"""Source/metadata audit only. Mac transports; SHA and AST execute on112."""
from pathlib import Path
import json,base64,subprocess,shlex
H=Path(__file__).absolute().parent;W=H.parents[2]
registry=H/'BC-six-model-reuse-and-claim-boundaries-20261031/current-six-model-registry-and-limits.json'
names=['forest_training_checkpoint.py','learned_identity.py','forest_potentials.py','forest_row_context.py','forest_training.py','forest_tracking.py','prediction_features.py','tracking_v2.py','paper_runtime.py']
files={n:W/'transvision/models/event_track_v2x'/n for n in names}
files.update({n:W/'tools/event_track_v2x'/n for n in ['run_paper.py','run_mht_tracking_v2.py','run_tracking_v2.py','audit_full_mht_validation_linux_l40.py']})
files['registry.json']=registry
reg=json.loads(registry.read_bytes())
for r in reg['current_models']:
 if r['dataset']!='spd':continue
 seed=r['seed'];files[f'checkpoint-{seed}.json']=Path(r['current_checkpoint']['path']);files[f'row-context-{seed}.json']=Path('/Volumes/Data/test/recover-before-fuse/artifacts/rbf-matching-seen-val-target-free-original-row-contexts-v1-20261004')/f'seed{seed}/manifest.json'
REMOTE=r'''
import sys,json,base64,hashlib,ast,datetime,copy
from pathlib import Path
p=json.load(sys.stdin);root=Path('/home/lbin/rbf-MHT-current-source-cache-contract-audit-20261102');root.mkdir(exist_ok=False)
for n,v in p.items():
 assert Path(n).name==n
 with (root/n).open('xb') as f:f.write(base64.b64decode(v,validate=True))
def sha_file(q):return hashlib.sha256(Path(q).read_bytes()).hexdigest()
assert sha_file(root/'registry.json')=='44ee9ccaa7afdd2703e4bc5a458b4c51903e419cdb40c3cb486b38757fc69200'
reg=json.loads((root/'registry.json').read_bytes());tree=ast.parse((root/'forest_training_checkpoint.py').read_bytes())
scoring=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SCORING_SOURCES' for t in n.targets))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='load_identity_checkpoint')
condition=next(n.test for n in fn.body if isinstance(n,ast.If) and 'SCORING_SOURCES' in ast.unparse(n.test))
original=compile(ast.Expression(condition),'original-checkpoint-source-predicate','eval');rows=[];controls=[]
oldtree=ast.parse((root/'audit_full_mht_validation_linux_l40.py').read_bytes());old_cache=next(ast.literal_eval(n.value) for n in oldtree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='CACHE_SHA' for t in n.targets))
for r in reg['current_models']:
 if r['dataset']!='spd':continue
 seed=r['seed'];cp=root/f'checkpoint-{seed}.json';assert sha_file(cp)==r['current_checkpoint']['sha256'];m=json.loads(cp.read_bytes());row=json.loads((root/f'row-context-{seed}.json').read_bytes())
 assert m['seed']==seed and m['model_sha256']==r['model_sha256'];assert row['seed']==seed and row['frozen_cache_identity']==m['frozen_cache_identity']==r['frozen_cache_identity']
 reject=eval(original,dict(manifest=m,SCORING_SOURCES=scoring,sha_file=sha_file,module=root));mismatches=[name for name in scoring if m['source_sha256'].get('transvision/models/event_track_v2x/'+name)!=sha_file(root/name)]
 for name in scoring:
  bad=copy.deepcopy(m);bad['source_sha256']['transvision/models/event_track_v2x/'+name]='0'*64
  assert eval(original,dict(manifest=bad,SCORING_SOURCES=scoring,sha_file=sha_file,module=root));controls.append(f'seed{seed}: reject scoring source {name}')
 rows.append(dict(seed=seed,checkpoint_SHA256=sha_file(cp),original_loader_source_predicate_rejects=reject,scoring_source_mismatches=mismatches,original_seen_val_context_manifest_SHA256=sha_file(root/f'row-context-{seed}.json'),seen_val_cache_manifest_SHA256=row['cache_manifest_sha256'],old_car_MHT_cache_manifest_SHA256=old_cache,cache_manifest_identity_matches_old_MHT=row['cache_manifest_sha256']==old_cache,current_model_and_seen_val_upstream_identity_equal=True,original_schedule_SHA256=row['original_schedule_sha256'],full_checkpoint_loader_executed=False))
report=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='MHT_current_source_and_seen_val_input_metadata_binding_audit',original_loader_source_predicate=ast.unparse(condition),scoring_source_names=scoring,three_seed_rows=rows,negative_source_controls=controls,source_pins={n:dict(bytes=(root/n).stat().st_size,sha256=sha_file(root/n)) for n in p},old_schedule_format='single JSON object with frames; source tools/event_track_v2x/run_tracking_v2.py:schedule_rows',paper_schedule_format='JSONL event dictionaries with deliveries; source tools/event_track_v2x/run_paper.py:main and paper_runtime.py:replay',original_schedule_bytes_not_transformed_or_admitted=True,required_next=['bind per-seed actual all-class cache manifest and frame payloads','derive full event schedule preserving original reference/decision/arrival and excluded unavailable source semantics; prove against original3316 events/21 sequences','retain explicit Linux execution-contract decision gate','train-only resource selection freeze and minimum3 isolated resource repeats','independent full MHT ledger and output/state/factor checks before formal evaluation'],actual_backend_constructed=False,weights_loaded=False,cache_payload_loaded=False,events_replayed=0,GT_read=False,formal_resource_evidence=False,scientific_acceptance=False,existing_sources_modified=False)
(root/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','lbin@10.100.35.112','python3 -B -c '+shlex.quote(REMOTE)],input=json.dumps({n:base64.b64encode(q.read_bytes()).decode() for n,q in files.items()}),text=True,capture_output=True,timeout=30)
(H/'MHT-current-source-cache-contract-audit-execution-20261102.json').write_text(json.dumps(dict(exit=r.returncode,stderr=r.stderr),indent=2)+'\n');assert r.returncode==0,r.stderr
(H/'MHT-current-source-cache-contract-audit-20261102.json').write_text(r.stdout+'\n');print(r.stdout)
