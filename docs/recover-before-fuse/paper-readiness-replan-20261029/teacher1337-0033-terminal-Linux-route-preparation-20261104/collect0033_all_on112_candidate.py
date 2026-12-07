from pathlib import Path
import argparse,base64,datetime,hashlib,importlib.util,json,subprocess,sys
HERE=Path(__file__).resolve().parent
POSTCHECK=HERE/"postcheck_original_rank6_completed.py"
REMOTE="\nfrom pathlib import Path\nimport subprocess,json,hashlib,base64,time\nroot=Path('/home/lbin/rbf-original1337-first0033-cache-numeric-20261030')\nname=root.name+'-numeric';state=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]['State']\nlogs=subprocess.run(['docker','logs',name],capture_output=True)\ninspect=json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]\nrecord=dict(at=time.time(),state=state,container_identity=dict(Id=inspect['Id'],Image=inspect['Image'],Path=inspect['Path'],Args=inspect['Args'],Name=inspect['Name']),files={},large_files=[])\nif state['Running']:\n record.update(last_logs=logs.stdout.decode().splitlines()[-4:],stderr=logs.stderr.decode())\nelse:\n for path in root.rglob('*'):\n  if not path.is_file():continue\n  assert not path.is_symlink()\n  h=hashlib.sha256()\n  with path.open('rb') as stream:\n   for block in iter(lambda:stream.read(4*1024**2),b''):h.update(block)\n  spec=dict(bytes=path.stat().st_size,sha256=h.hexdigest())\n  if spec['bytes']>2*1024**2:\n   record['large_files'].append(dict(name=str(path.relative_to(root)),**spec));continue\n  raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==spec['sha256']\n  record['files'][str(path.relative_to(root))]=dict(base64=base64.b64encode(raw).decode(),**spec)\n for name,raw in [('numeric.stdout.log',logs.stdout),('numeric.stderr.log',logs.stderr)]:\n  record['files'][name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())\nprint(json.dumps(record))\n"

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()

def main():
 assert sys.platform=="linux" and not sys.flags.optimize
 ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);ap.add_argument("--original7-proof",type=Path,required=True);args=ap.parse_args()
 out=args.output.absolute();assert out.is_relative_to(HERE) and not any(p.is_symlink() for p in (out,*out.parents))
 assert args.original7_proof.is_file();out.mkdir(exist_ok=False)
 result=subprocess.run([sys.executable,"-c",REMOTE],capture_output=True,text=True)
 assert result.returncode==0,result.stderr
 d=json.loads(result.stdout);assert d["state"]["Running"] is False,"collect only terminal original attempt"
 pins={}
 for name,spec in d['files'].items():
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  raw=base64.b64decode(spec['base64'],validate=True)
  assert len(raw)==spec['bytes'] and hashlib.sha256(raw).hexdigest()==spec['sha256']
  f=out/'readback'/rel;f.parent.mkdir(parents=True,exist_ok=True)
  with f.open('xb') as stream:stream.write(raw)
  assert sha(f)==spec['sha256'];pins[name]={k:spec[k] for k in ['bytes','sha256']}
 (out/'all-small-files-SHA-readback.json').write_text(json.dumps(pins,indent=2)+'\n')
 identity=d['container_identity'];assert identity['Image']=='sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
 assert '/job/run_first0033_complete_cache_candidate.py' in identity['Args']
 assert d['state']['Status']=='exited' and d['state']['ExitCode']==0,'Failure retained; no automatic retry'
 root=out/'readback';cp=root/'first0033-complete-cache-candidate-contract.json'
 assert cp.read_bytes()==(HERE/cp.name).read_bytes();c=json.loads(cp.read_bytes())
 manifest=json.loads((HERE/'candidate-stage-manifest.json').read_bytes())
 assert sha(root/'candidate-stage-manifest.json')==sha(HERE/'candidate-stage-manifest.json')
 for spec in manifest['files']:
  if spec['name'].endswith('.gz'):continue
  assert sha(root/spec['name'])==spec['sha256']
 sealed=json.loads((root/'sealed.json').read_bytes())
 assert d['large_files']==[dict(name='sample/sequence-0.compact.sqlite.gz',bytes=sealed['stored_bytes'],sha256=sealed['stored_sha256'])]
 v=root/'output/verification';terminal=json.loads((v/'terminal.json').read_bytes());report=json.loads((v/'sequence-numeric-result.json').read_bytes());storage=json.loads((v/'independent-storage.json').read_bytes());factor=json.loads((v/'original-factors.json').read_bytes())
 assert terminal['status']=='completed' and terminal['sequence_numeric_passed'] and terminal['verified_scratch_released']
 assert terminal['contract_sha256']==report['contract_sha256']==sha(cp)
 assert sha(v/'sequence-numeric-result.json')==terminal['numeric_result_sha256'] and sha(v/'independent-storage.json')==terminal['independent_storage_sha256']
 assert report['unchanged_six_oracles_complete'] and report['sequence_id']=='0033' and report['seed']==1337
 assert report['original_database_sha256']=='a5f9761d15d356956e397462000b5e8b749e996de48a4a53f2b3cd8f23e07986'
 assert report['compact_database_sha256']=='ef96fa885ff5c30411b04e5bb2ba03f5df94967bb47c8d7f5fa345eabfd9daba'
 assert storage['all_raw_witness_SHA_pass'] and storage['witnesses']==26835 and storage['typed_tables']==334
 assert sha(POSTCHECK)=='61a6ea943a1206fdb77364ee12ac2a8ba7f1291db4f0b4df47effeeb4e8467bc'
 spec=importlib.util.spec_from_file_location('original_unchanged_teacher_report_postconditions',POSTCHECK);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
 n=report['numeric'];assert n['targets']['events']==189 and n['causal']['observations']==3679
 context=n['runtime_raw_cache203_context'];assert context['complete_original_sequence'] and context['sequence_id']=='0033' and context['seed']==1337
 for key,value in common.COMMON.items():assert context[key]==value
 for key in ['structure','fresh_state','action','runtime_raw_cache203_context','targets']:assert n[key]['atol']==n[key]['rtol']==1e-8
 postconditions=common.original_postconditions(n)
 assert factor['sequence']=='0033' and factor['original_database_SHA']==report['original_database_sha256']
 assert factor['factor_report']['rows']==3679 and factor['factor_report']['atol']==factor['factor_report']['rtol']==1e-4
 # Refresh registered source identity without re-downloading the whole archive.
 from clearml import Task
 task=Task.get_task(task_id=c['task_id']);task.reload();archive=task.artifacts[c["artifact"]]
 assert archive.hash==c['archive_sha256'] and archive.size==c['archive_bytes']
 source=json.loads((root/'source_preparation.json').read_bytes())
 source_proof=json.loads(args.original7_proof.read_bytes())
 assert source_proof["all7_full_source_SHA_passed_on112"] is True and source_proof["sequence"]=="0033"
 assert source_proof["source_preparation_SHA"]==sha(HERE/"source_preparation.json")
 expected={m["path"]:(m["bytes"],m["sha256"]) for m in source["original_files"]}
 observed={m["path"]:(m["bytes"],m["sha256"]) for m in source_proof["files"]}
 assert len(expected)==len(observed)==7 and expected==observed
 assert source_proof["successful_numeric_container_id"]==identity["Id"]
 assert source_proof["Mac_computation"] is False and source_proof["remote_payload_saved"] is False
 for name,spec in pins.items():assert sha(root/name)==spec['sha256']
 proof=dict(at=datetime.datetime.now().astimezone().isoformat(),sequence='0033',seed=1337,events=189,observations=3679,
  teacher_model_improvement_labels=n['targets']['labels'],factor_rows=3679,actual_container_exit_code=0,actual_SSH_exit_code=0,
  all_small_outputs_and_source_SHA_read_back=True,source_gzip_full_SHA_reread_on112=True,
  registered_original_archive_size_SHA_refreshed=True,all7_original_source_members_current_SHA_reread=True,postconditions=postconditions,
  original_six_numeric_oracles_passed=True,original_factor_report=factor['factor_report'],
  semantic_ATOL_RTOL=[1e-8,1e-8],factor_ATOL_RTOL=[1e-4,1e-4],contract_SHA=sha(cp),
  target_report=str(v/'sequence-numeric-result.json'),target_report_SHA=sha(v/'sequence-numeric-result.json'),
  source_preserved=True,existing0060_and_A100_unmodified=True,full46_accepted=False,priority_training_admitted=False,
  model_improvement_not_identity_risk=True,formal_resource_comparison=False,automatic_retry=False)
 (out/'first0033-complete-source-target-factor-readback.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))

if __name__=="__main__":main()
