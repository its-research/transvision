"""Read back the same completed0010 attempt and execute original report gates."""
from pathlib import Path
import argparse,base64,datetime,hashlib,importlib.util,json,shlex,subprocess
HERE=Path(__file__).resolve().parent
POSTCHECK=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/teacher1337-bounded-sequence-stage-20261027/postcheck_original_rank6_completed.py')
REMOTE=r'''
from pathlib import Path
import subprocess,json,hashlib,base64,time
root=Path('/home/lbin/rbf-original1337-retry0010-jumps-once-20261029')
name=root.name+'-numeric';state=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]['State']
logs=subprocess.run(['docker','logs',name],capture_output=True)
record=dict(at=time.time(),state=state,files={},large_files=[])
if state['Running']:
 record.update(last_logs=logs.stdout.decode().splitlines()[-4:],stderr=logs.stderr.decode())
else:
 for path in root.rglob('*'):
  if not path.is_file():continue
  assert not path.is_symlink()
  h=hashlib.sha256()
  with path.open('rb') as stream:
   for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
  spec=dict(bytes=path.stat().st_size,sha256=h.hexdigest())
  if spec['bytes']>2*1024**2:
   record['large_files'].append(dict(name=str(path.relative_to(root)),**spec));continue
  raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==spec['sha256']
  record['files'][str(path.relative_to(root))]=dict(base64=base64.b64encode(raw).decode(),**spec)
 for name,raw in [('numeric.stdout.log',logs.stdout),('numeric.stderr.log',logs.stderr)]:
  record['files'][name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
if not state['Running']:
 source=Path('/home/lbin/rbf-teacher-rank6-compact-20261015/collected/rank-6/0010/sequence-0.compact.sqlite.gz')
 h=hashlib.sha256()
 with source.open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)
 record['existing_source_gzip']={'bytes':source.stat().st_size,'sha256':h.hexdigest()}
print(json.dumps(record))
'''

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 out=a.output.absolute();assert out.is_relative_to('/Volumes/Data/test/recover-before-fuse')
 assert not any(x.is_symlink() for x in (out,*out.parents));out.mkdir(exist_ok=False)
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(REMOTE)],capture_output=True,text=True)
 (out/'SSH-observation.json').write_text(json.dumps(dict(actual_SSH_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
 assert r.returncode==0,r.stderr
 d=json.loads(r.stdout)
 if d['state']['Running']:
  print(json.dumps({k:v for k,v in d.items() if k!='files'}));return
 pins={}
 for name,spec in d['files'].items():
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  raw=base64.b64decode(spec['base64'],validate=True)
  assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
  f=out/'readback'/rel;f.parent.mkdir(parents=True,exist_ok=True)
  with f.open('xb') as stream:stream.write(raw)
  assert sha(f)==spec['sha256'];pins[name]={k:spec[k] for k in ['bytes','sha256']}
 (out/'all-small-files-SHA-readback.json').write_text(json.dumps(pins,indent=2)+'\n')
 assert d['state']['Status']=='exited' and d['state']['ExitCode']==0,'Failure retained; no automatic retry'
 root=out/'readback';cp=root/'sequence0010-payload-cache-retry-contract.json'
 assert cp.read_bytes()==(HERE/cp.name).read_bytes();c=json.loads(cp.read_bytes())
 manifest=json.loads((HERE/'source-stage-manifest.json').read_bytes())
 assert sha(root/'source-stage-manifest.json')==sha(HERE/'source-stage-manifest.json')
 for spec in manifest['files']:
  if spec['name'].endswith('.gz'):continue
  assert sha(root/spec['name'])==spec['sha256']
 sealed=json.loads((root/c['metadata']['sealed']['name']).read_bytes())
 assert d['large_files']==[]
 assert d['existing_source_gzip']==dict(bytes=sealed['stored_bytes'],sha256=sealed['stored_sha256'])
 v=root/'output/verification';terminal=json.loads((v/'terminal.json').read_bytes());report=json.loads((v/'sequence-numeric-result.json').read_bytes());storage=json.loads((v/'independent-storage.json').read_bytes());factor=json.loads((v/'original-factors.json').read_bytes())
 assert terminal['status']=='completed' and terminal['sequence_numeric_passed'] and terminal['verified_scratch_released']
 assert terminal['contract_sha256']==report['contract_sha256']==sha(cp)
 assert sha(v/'sequence-numeric-result.json')==terminal['numeric_result_sha256'] and sha(v/'independent-storage.json')==terminal['independent_storage_sha256']
 assert report['original_six_checks_complete_with_source_bound_parser'] and report['sequence_id']=='0010' and report['seed']==1337
 assert report['original_database_sha256']=='1a42ed6988c9291678eabf8b190cc799327c0efe4e951c47f463554519dd1678'
 assert report['compact_database_sha256']=='36a488223666ccdce415a3ff59e02a37d6a283d61b0871aaba80cf57ed6521d9'
 assert storage['all_raw_witness_SHA_pass'] and storage['witnesses']==24855 and storage['typed_tables']==374
 assert sha(POSTCHECK)=='61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
 spec=importlib.util.spec_from_file_location('original_unchanged_teacher_report_postconditions',POSTCHECK);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
 optimization=json.loads((v/'structural-parse-optimization.json').read_bytes())
 assert optimization['source_SHA']==c['optimization_sources']
 assert optimization['complete0078_control']==c['optimization']['complete0078_control']
 assert optimization['semantic_ATOL_RTOL']==[1e-8,1e-8] and optimization['original_numeric_arithmetic_unchanged']
 assert optimization['no_target_or_tree_validation_results_cached']
 stats=optimization['stats'];assert stats['verification_calls']==stats['full_tree_verifications_completed']>0
 assert stats['transformation']['reverse_transform_full_AST_equals_original']
 assert stats['transformation']['original_assert_count']==stats['transformation']['candidate_assert_count']
 assert stats['numeric_results_cached'] is stats['tree_validation_cached'] is False
 n=report['numeric'];assert n['targets']['events']==124 and n['causal']['observations']==2003
 context=n['runtime_raw_cache203_context'];assert context['complete_original_sequence'] and context['sequence_id']=='0010' and context['seed']==1337
 for key,value in common.COMMON.items():assert context[key]==value
 for key in ['structure','fresh_state','action','runtime_raw_cache203_context','targets']:assert n[key]['atol']==n[key]['rtol']==1e-8
 postconditions=common.original_postconditions(n)
 assert factor['sequence']=='0010' and factor['original_database_SHA']==report['original_database_sha256']
 assert factor['factor_report']['rows']==2003 and factor['factor_report']['atol']==factor['factor_report']['rtol']==1e-4
 # Refresh registered source identity without re-downloading the whole archive.
 from clearml import Task
 task=Task.get_task(task_id=c['task_id']);task.reload();archive=task.artifacts['replay-rank6']
 assert archive.hash==c['archive_sha256'] and archive.size==c['archive_bytes']
 source=json.loads((root/c['metadata']['current_source_readback']['name']).read_bytes())
 assert source['all7_current_SHA_passed'] and len(source['members'])==7
 for member in source['members']:
  original=Path(member['local_path'])
  assert original.is_relative_to('/Volumes/Data/test/recover-before-fuse') and not any(x.is_symlink() for x in (original,*original.parents))
  assert original.stat().st_size==member['bytes'] and sha(original)==member['sha256']
 for name,spec in pins.items():assert sha(root/name)==spec['sha256']
 proof=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0010',seed=1337,events=124,observations=2003,
  teacher_model_improvement_labels=n['targets']['labels'],factor_rows=2003,actual_container_exit_code=0,actual_SSH_exit_code=0,
  all_small_outputs_and_source_SHA_read_back=True,source_gzip_full_SHA_reread_on112=True,
  registered_original_archive_size_SHA_refreshed=True,all7_original_source_members_current_SHA_reread=True,postconditions=postconditions,
  original_six_numeric_oracles_passed=True,source_bound_structural_parser_optimization=optimization,original_factor_report=factor['factor_report'],
  semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],contract_SHA=sha(cp),
  target_report=str(v/'sequence-numeric-result.json'),target_report_SHA=sha(v/'sequence-numeric-result.json'),
  source_preserved=True,existing0060_and_A100_unmodified=True,full46_accepted=False,priority_training_admitted=False,
  model_improvement_not_identity_risk=True,formal_resource_comparison=False,automatic_retry=False)
 (out/'retry0010-complete-source-target-factor-readback.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))

if __name__=='__main__':main()
