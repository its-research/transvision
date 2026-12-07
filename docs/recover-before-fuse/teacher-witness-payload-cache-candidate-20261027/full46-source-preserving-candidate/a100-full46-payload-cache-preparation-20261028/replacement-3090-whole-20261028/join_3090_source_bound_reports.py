"""Read-only full46 join preserving real original and candidate report identities.

No report header is rewritten. Source groups use their own original per-report
loop in isolated interpreters. No model, oracle or numerical replay is invoked.
"""
from pathlib import Path,PurePosixPath
import argparse,ast,copy,datetime,hashlib,importlib.util,json,subprocess,sys,tarfile,shutil
HERE=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027/full46-source-preserving-candidate/source-aware-full46-join-preparation')
D=HERE.parents[2]
OLD_PACKAGE=D/'teacher-a100-numeric-migration-20261026/inputs.tar'
CANDIDATE=HERE.parent/'restored112-numeric-storage-preparation/entry'
A100_CANDIDATE=HERE.parent/'a100-full46-payload-cache-preparation-20261028/entry'
PACKAGE_SHA='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
MANIFESTS={'original_a100':'28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04','restored112_payload_cache':'22264083779326a8f55960c5f202b7af75efaf48d1a81dc31b6ff73975a675b9','a100_payload_cache':'af44a7f8ac5488153b0e6894ba0bba682c6b5a250c608c0006bf69507858a6f4'}
DRIVERS={'original_a100':'5da60000d13649f432149fe664bd043c1a1b595dbf0d5ccc81fc59891e81c631','restored112_payload_cache':'300276af188ba8d0e2647ab09d0be67920915740fd22a08baee3deb48b9e2dfd','a100_payload_cache':'9e54e2288ddf5148ae8cf8008e3f90c891332e5a6ccc2d83f74fb8412c4feab3'}
JOINERS={'original_a100':'cd90e4f7b374ef7f1c680bda1974304c32b242421f4e5798c2dc97fea1bb6b3e','restored112_payload_cache':'19e395829a9490c5215bbac939502be1ccf43876cc12587530427556d2ab6a28','a100_payload_cache':'19e395829a9490c5215bbac939502be1ccf43876cc12587530427556d2ab6a28'}
# Original join SHA is pinned from the complete SHA-verified original package.
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def ordinary(p):
 p=Path(p).absolute();assert not any(x.is_symlink() for x in (p,*p.parents));return p
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def source_stage(out):
 assert digest(OLD_PACKAGE)==PACKAGE_SHA
 old=out/'original-source';old.mkdir()
 with tarfile.open(OLD_PACKAGE) as tar:
  for m in tar:
   assert m.isfile() and len(PurePosixPath(m.name).parts)==1
   if m.name.endswith('.py') or m.name=='input-manifest.json':
    with (old/m.name).open('xb') as f:shutil.copyfileobj(tar.extractfile(m),f)
 assert digest(old/'input-manifest.json')==MANIFESTS['original_a100']
 assert digest(CANDIDATE/'candidate-input-manifest.json')==MANIFESTS['restored112_payload_cache']
 a=json.loads((old/'input-manifest.json').read_bytes());b=json.loads((CANDIDATE/'candidate-input-manifest.json').read_bytes())
 # Only declared verifier-source metadata differs. All original data/model/event/row fields must be byte-canonically identical.
 assert {k:v for k,v in a.items() if k!='driver_pins'}=={k:v for k,v in b.items() if k not in ('driver_pins','verification_source_chain')}
 assert {k:v for k,v in a['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}=={k:v for k,v in b['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}
 c=json.loads((A100_CANDIDATE/'candidate-input-manifest.json').read_bytes())
 assert digest(A100_CANDIDATE/'candidate-input-manifest.json')==MANIFESTS['a100_payload_cache']
 assert {k:v for k,v in c.items() if k not in ('driver_pins','verification_source_chain')}=={k:v for k,v in b.items() if k not in ('driver_pins','verification_source_chain')}
 assert {k:v for k,v in c['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}=={k:v for k,v in b['driver_pins'].items() if k!='run_mixed_teacher_numeric.py'}
 for protocol,root in [('original_a100',old),('restored112_payload_cache',CANDIDATE),('a100_payload_cache',A100_CANDIDATE)]:
  assert digest(root/'run_mixed_teacher_numeric.py')==DRIVERS[protocol] and digest(root/'join_mixed_teacher_numeric.py')==JOINERS[protocol]
 return {'original_a100':old,'restored112_payload_cache':CANDIDATE,'a100_payload_cache':A100_CANDIDATE},a,{'data_model_events_archives_and_original_source_bindings_identical':True,'only_manifest_differences':['driver_pins/run_mixed_teacher_numeric.py','verification_source_chain'],'original_package_sha256':PACKAGE_SHA,'manifest_sha256_by_verifier':MANIFESTS,'driver_sha256_by_verifier':DRIVERS,'report_headers_rewritten':False}

def source_worker(protocol,root,indexpath,out):
 root=ordinary(root);manifest=root/('input-manifest.json' if protocol=='original_a100' else 'candidate-input-manifest.json')
 assert digest(manifest)==MANIFESTS[protocol] and digest(root/'run_mixed_teacher_numeric.py')==DRIVERS[protocol] and digest(root/'join_mixed_teacher_numeric.py')==JOINERS[protocol]
 sys.path.insert(0,str(root));spec=importlib.util.spec_from_file_location('actual_source_join',root/'join_mixed_teacher_numeric.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);data=mod.read_manifest(manifest,MANIFESTS[protocol])
 source=next(n for n in ast.parse((root/'join_mixed_teacher_numeric.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='join')
 isloop=lambda n:isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=='reports' and isinstance(n.target,ast.Name) and n.target.id=='r'
 loop=next(n for n in source.body if isloop(n));derived=copy.deepcopy(source);derived.name='source_subset_only';i=next(i for i,n in enumerate(derived.body) if isloop(n));derived.body=derived.body[:i+1];derived.body[0]=ast.parse('assert len(data["rows"])==46 and 0<len(reports)<=46').body[0]
 derived.body+=ast.parse('return {"sequences":sorted(seen),"labels":labels,"producer_counts":source_counts,"common_factor_reference":reference,"source_group_only":True,"full46_accepted":False}').body
 assert ast.dump(loop,include_attributes=False)==ast.dump(next(n for n in derived.body if isloop(n)),include_attributes=False)
 count=sum(isinstance(n,ast.Assert) for n in ast.walk(loop));assert count=={'original_a100':29,'restored112_payload_cache':30,'a100_payload_cache':30}[protocol]
 ns=dict(vars(mod));exec(compile(ast.fix_missing_locations(ast.Module(body=[derived],type_ignores=[])),'<source-unchanged-per-report-subset>','exec'),ns)
 records=json.loads(Path(indexpath).read_bytes());proof={'protocol':protocol,'source_path':str(root),'joiner_sha256':digest(root/'join_mixed_teacher_numeric.py'),'all_original_per_report_assertions_preserved':count,'loop_AST_sha256':hashlib.sha256(ast.dump(loop,include_attributes=False).encode()).hexdigest(),'original_oracle_pins':mod.PINS,'source_manifest_validated':True,'report_headers_rewritten':False,'numeric_reexecution':False,'full46_accepted':False}
 if records:
  reports=[]
  for row in records:
   p=ordinary(row['path']);assert digest(p)==row['sha256'];r=json.loads(p.read_bytes());assert r['sequence_id']==row['sequence_id'] and r['manifest_sha256']==MANIFESTS[protocol] and r['driver_sha256']==DRIVERS[protocol];reports.append(r)
  proof['subset']=ns['source_subset_only'](reports,data,MANIFESTS[protocol]);assert all(digest(ordinary(r['path']))==r['sha256'] for r in records)
 else:proof['subset']=None
 save(Path(out),proof)

def transport_receipt(row):
 report=ordinary(row['path']);proofpath=ordinary(row['collection_receipt_path']);assert digest(report)==row['sha256'] and digest(proofpath)==row['collection_receipt_sha256'];proof=json.loads(proofpath.read_bytes());sid=row['sequence_id']
 if row['protocol']=='original_a100':
  assert proof['task_id']=='cf529ba944c04448bb371e1b45a98a7c' and proof['all_downloaded_SHA_read_back'] is True and sid in proof['available_registered_sequences']
  rec=proof['downloaded_artifacts']['independent-targets-'+sid];assert rec['sha256']==row['sha256'] and ordinary(rec['path'])==report
 elif row['protocol']=='restored112_payload_cache':
  # Current separately prepared candidate admits only complete0087; future scopes need their own collection contract.
  assert sid=='0087' and proof['sequence']==sid and proof['all_output_bytes_SHA_read_back'] is True and proof['container_exit_code']==0
  assert proof['source_proof']['manifest_sha256']==MANIFESTS[row['protocol']] and proof['all_original_per_report_checks']['checked_sequences']==[sid]
  transport=json.loads((proofpath.parent/'all-output-SHA-readback.json').read_bytes());assert transport['all_remote_local_SHA_equal'] is True
  rec=transport['files']['output/independent-targets.json'];assert rec['sha256']==row['sha256'] and report==proofpath.parent/'readback/output/independent-targets.json'
 else:
  assert row['protocol']=='a100_payload_cache'
  assert proof['kind']=='teacher3407_3090_payload_cache_remaining45_terminal_collection_v1'
  assert proof['all_downloaded_SHA_read_back'] is True and proof['task_status_snapshot']=='completed'
  assert proof['manifest_sha256']==MANIFESTS['a100_payload_cache']
  assert proof['task_source_sha256']=='5d5d7a0805dcaddd8dbb78107fb4d980bcc1fc606fdc3bcbc59555b0444d4da2'
  assert proof['source_overlay_sha256']=='6b852d9db25b374d600fdb95f6db9bd03c5eedb253dd248683e9d4bf3eefd229'
  submission=ordinary(proof['submission_path']);assert digest(submission)==proof['submission_sha256']
  admitted=json.loads(submission.read_bytes());assert admitted['task_id']==proof['task_id']
  assert admitted['source_sha256']==proof['task_source_sha256'] and admitted['overlay_sha256']==proof['source_overlay_sha256']
  assert admitted['manifest_sha256']==MANIFESTS['a100_payload_cache'] and admitted['reuse0087_original_report_SHA']=='e9da0d0696c9034ab5cbb06883f5e19c7ce3d8821a1e89c54e9a3aa17a514de3'
  assert len(proof['available_registered_sequences'])==45 and len(set(proof['available_registered_sequences']))==45
  assert '0087' not in proof['available_registered_sequences'] and sid in proof['available_registered_sequences']
  assert proof['orchestration']['errors']==[] and proof['orchestration']['completed_report_count']==45
  assert proof['source_execution_contract']['task_id']==proof['task_id']
  assert proof['source_execution_contract']['input_manifest_sha256']==MANIFESTS['a100_payload_cache']
  assert proof['source_execution_contract']['candidate_overlay_SHA']==proof['source_overlay_sha256']
  assert proof['source_execution_contract']['reused_report_SHA']==admitted['reuse0087_original_report_SHA']
  rec=proof['downloaded_artifacts']['independent-targets-'+sid];assert rec['sha256']==row['sha256'] and ordinary(rec['path'])==report
  exe=proof['downloaded_artifacts']['execution-'+sid];execution=ordinary(exe['path']);assert digest(execution)==exe['sha256']
  execution_data=json.loads(execution.read_bytes());assert execution_data['sequence']==sid and execution_data['failure'] is None
 return json.loads(report.read_bytes())

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path);ap.add_argument('--index',type=Path);ap.add_argument('--index-sha256');ap.add_argument('--preflight-only',action='store_true');ap.add_argument('--worker',choices=list(MANIFESTS));ap.add_argument('--source',type=Path);ap.add_argument('--records',type=Path);ap.add_argument('--worker-output',type=Path);args=ap.parse_args();assert not sys.flags.optimize
 if args.worker:source_worker(args.worker,args.source,args.records,args.worker_output);return
 out=ordinary(args.output);assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse'));out.mkdir(exist_ok=False);roots,data,bindings=source_stage(out);save(out/'manifest-semantic-binding.json',bindings)
 records=[]
 if not args.preflight_only:
  assert args.index and args.index_sha256 and digest(ordinary(args.index))==args.index_sha256;records=json.loads(args.index.read_bytes())['reports']
  expected={r['sequence_id']:r for r in data['rows']};assert len(records)==len(expected)==46
  assert len({r['sequence_id'] for r in records})==46 and {r['sequence_id'] for r in records}==set(expected)
  assert len({str(ordinary(r['path'])) for r in records})==46
  for row in records:assert row['protocol'] in MANIFESTS;transport_receipt(row)
 groups={name:[r for r in records if r['protocol']==name] for name in MANIFESTS};proofs={}
 for protocol,root in roots.items():
  groupindex=out/(protocol+'-reports.json');save(groupindex,groups[protocol]);dest=out/(protocol+'-source-check.json')
  subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',protocol,'--source',str(root),'--records',str(groupindex),'--worker-output',str(dest)],check=True)
  proofs[protocol]=json.loads(dest.read_bytes())
 # Frozen numerical operators are identical; only the explicitly bound payload reader differs.
 pins=[p['original_oracle_pins'] for p in proofs.values()];assert {k:v for k,v in pins[0].items() if k!='compact_teacher_live_reader.py'}=={k:v for k,v in pins[1].items() if k!='compact_teacher_live_reader.py'}
 assert all({k:v for k,v in pins[0].items() if k!='compact_teacher_live_reader.py'}=={k:v for k,v in x.items() if k!='compact_teacher_live_reader.py'} for x in pins)
 if args.preflight_only:
  save(out/'source-preflight.json',{'all_source_checks_passed':True,'original_per_report_assertions':{k:v['all_original_per_report_assertions_preserved'] for k,v in proofs.items()},'reports_validated':0,'numeric_executed':False,'full46_accepted':False});print('Source-only preflight passed; no numerical report or full46 acceptance claimed.');return
 reports=[transport_receipt(row) for row in records];subsets=[p['subset'] for p in proofs.values() if p['subset'] is not None];assert len(set(r['sequence_id'] for r in reports))==46
 assert sum(r['events'] for r in reports)==7445 and sum(r['original_factors']['rows'] for r in reports)==223355
 counts={data['old_source_task']:0,data['collection_task']:0}
 for r in reports:counts[r['source_task']]+=1
 assert counts=={data['old_source_task']:11,data['collection_task']:35} and all(r['original_factors']['reference_binding']==reports[0]['original_factors']['reference_binding'] for r in reports)
 assert sum(s['labels'] for s in subsets)==sum(r['numeric']['labels'] for r in reports)
 assert digest(args.index)==args.index_sha256
 result={'at':datetime.datetime.now().astimezone().isoformat(),'sequences':46,'events':7445,'factor_rows':223355,'targets':sum(r['numeric']['labels'] for r in reports),'actual_verifier_source_counts':{k:len(v) for k,v in groups.items()},'production_source_counts':counts,'source_check_files':{k:{'path':str(out/(k+'-source-check.json')),'sha256':digest(out/(k+'-source-check.json'))} for k in groups},'report_index_sha256':args.index_sha256,'all46_complete_reports_numerically_joined':True,'all_original_per_report_gates_preserved':True,'report_headers_rewritten':False,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4],'formal_resource_comparison':False,'full_teacher_scientific_acceptance':False,'priority_training_admitted':False,'full_A_K_complete':False}
 save(out/'complete46-source-bound-numeric-join.json',result);print(json.dumps(result))
if __name__=='__main__':main()
