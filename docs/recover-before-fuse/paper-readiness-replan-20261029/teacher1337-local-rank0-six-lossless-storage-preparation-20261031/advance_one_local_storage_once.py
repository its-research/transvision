"""Advance one source-qualified local storage case only after original17 complete."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,shutil,subprocess
HERE=Path(__file__).resolve().parent
MANIFEST=HERE/'six-source-bound-storage-preparation.json'
MANIFEST_SHA='6ceb892d143410bdbc8e3bc78a7288b55f951451e7592206d0248ee2005629d6'
CONTROLS_SHA='9c8d8767e923908d3890cc11edbea5aa5a7f16636057ed3e58dea64be756da5d'
ORIGINAL_ADVANCER=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-remaining17-local-storage-preparation-20261030T075419/advance_one_local_storage_once.py')
ORIGINAL_ADVANCER_SHA='9caec4ce3c4f791c8081a59a82853fe1e38ee0cc865776b138d54b53e78d7e76'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def validate_predecessor_collection(row,prep,result,read_ref,stat_identity):
 assert result['kind']=='completed_local_storage_source_bound_final_readback_v1'
 assert result['source_preparation']==row['preparation']
 assert result['seed']==1337 and result['sequence']==row['sequence']
 assert result['source_task']==prep['source_task']=='da292c8e4a084b689f8b1daedbc42cbd'
 assert result['original_source_SHA']==prep['database']['sha256'] and result['original_source_bytes']==prep['database']['bytes']
 assert result['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and result['all_schema_witness_key_order_and_original_witness_bytes_verified']
 assert result['storage_fidelity_only'] and result['all_original_and_intermediate_files_preserved']
 assert not result['new_numerical_acceptance'] and not result['source_transfer'] and not result['full_teacher_or_A_K_complete']
 for key in ('original_complete_receipt','independent_byte_and_typed_table_receipt','sealed_readback'):
  read_ref(result[key])
 assert read_ref(result['actual_exit'])['exit_code']==0
 assert len(result['qualified_file_stat_identities'])>=3
 for name,expected in result['qualified_file_stat_identities'].items():assert stat_identity(name)==expected
 return True

def stat_identity(path):
 q=Path(path);assert q.is_file() and not any(z.is_symlink() for z in [q,*q.parents]);z=q.stat();return [z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns,z.st_ctime_ns]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute-one-storage',action='store_true');args=ap.parse_args()
 assert sha(MANIFEST)==MANIFEST_SHA and sha(HERE/'local-source-admission-controls.json')==CONTROLS_SHA
 controls=json.loads((HERE/'local-source-admission-controls.json').read_bytes());assert controls['passed']==21 and controls['actual_storage_attempts_started']==0
 assert sha(ORIGINAL_ADVANCER)==ORIGINAL_ADVANCER_SHA
 spec=importlib.util.spec_from_file_location('unchanged_original_storage_state_helpers',ORIGINAL_ADVANCER);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 _,previous=old.inspect()
 if not previous.get('all17_complete'):
  print(json.dumps(dict(held='original17_complete_source_storage_collections_required_before_new_six',original17_states=previous['states'],new_storage_started=False,numeric_execution=False)));return
 # A worker terminal receipt alone is insufficient: original final SHA collectors remain mandatory.
 for state in previous['states']:
  folder=Path(state['receipt']).parent.parent;collection=folder/'complete-storage-qualified-followup.json'
  if not collection.exists():
   print(json.dumps(dict(held='original17_final_SHA_collector_missing',sequence=state['sequence'],new_storage_started=False)));return
  result=json.loads(collection.read_bytes());assert result['sequence']==state['sequence'] and result['full_stored_and_decoded_SHA_reread_on_terminal_collection'] and not result['new_numerical_acceptance']
  for name,expected in result['qualified_file_stat_identities'].items():
   q=Path(name);z=q.stat();assert [z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns,z.st_ctime_ns]==expected
 manifest=json.loads(MANIFEST.read_bytes());assert len(manifest['entries'])==6 and manifest['original17_storage_must_all_complete_first']
 assert manifest['prior_rank1_six_storage_must_all_complete_first']
 predecessor=old.read_ref(manifest['prior_rank1_storage_manifest']);assert len(predecessor['entries'])==6
 for row in predecessor['entries']:
  prep=old.read_ref(row['preparation']);folder=Path(row['entry']['path']).parent
  assert sha(row['entry']['path'])==row['entry']['sha256']==prep['entry_sha256']
  state=old.completed_storage(folder,prep);collection=folder/'complete-storage-qualified-followup.json'
  if state['state']!='complete_storage_only' or not collection.exists():
   print(json.dumps(dict(held='prior_rank1_six_full_original_storage_collection_required',sequence=row['sequence'],state=state['state'],new_storage_started=False)));return
  validate_predecessor_collection(row,prep,json.loads(collection.read_bytes()),old.read_ref,stat_identity)

 source=old.read_ref(manifest['qualified_local_source']);assert source['kind']=='first_local_rank_original_source_materialization_collection_v1'
 auth=old.read_ref(manifest['first_local_source_authority']);assert auth['approved'] and auth['first_source_preparation_and_extraction_with_qualified_inputs_allowed']
 assert auth['no_source_or_failed_result_deletion'] and auth['new_failure_no_automatic_retry']
 rows={r['sequence']:r for r in manifest['entries']};states=[];next_sid=None
 for sid in manifest['execution_order_by_source_bytes_only_not_runtime_prediction']:
  row=rows[sid];prep=old.read_ref(row['preparation']);assert sha(row['entry']['path'])==prep['entry_sha256']==row['entry']['sha256']
  state=old.completed_storage(Path(row['entry']['path']).parent,prep);states.append(state)
  if state['state']!='complete_storage_only' and next_sid is None:next_sid=sid
 if any(s['state'] not in ['complete_storage_only','not_started'] for s in states):
  print(json.dumps(dict(held='inspect_same_existing_storage_attempt_no_restart_or_skip',states=states,new_storage_started=False)));return
 if not args.execute_one_storage or next_sid is None:
  print(json.dumps(dict(next_sequence=next_sid,states=states,all6_complete=next_sid is None,execution=False)));return
 row=rows[next_sid];prep=old.read_ref(row['preparation']);folder=Path(row['entry']['path']).parent
 assert not (folder/'attempt-once').exists() and not (folder/'launch.json').exists()
 for source_pin in prep['source_pins']:assert sha(source_pin['path'])==source_pin['sha256']
 import sys;sys.path.insert(0,str(HERE));from local_original_source_admission import admit_source
 admit_source(prep,source)
 free=shutil.disk_usage(folder).free;assert free>2*prep['max_storage_output_bytes']+prep['free_storage_reserve_bytes']
 pressure=subprocess.run(['/usr/bin/memory_pressure','-Q'],capture_output=True,text=True);assert pressure.returncode==0
 with (folder/'resource-prelaunch.json').open('x') as f:json.dump(dict(at=datetime.datetime.now().astimezone().isoformat(),external_free_bytes=free,memory_pressure_query=pressure.stdout,no_new_CPU_RAM_thread_affinity_or_GPU_limits=True),f,indent=2)
 with (folder/'launch.json').open('x') as f:
  with (folder/'supervisor.stdout.log').open('x') as out,(folder/'supervisor.stderr.log').open('x') as err:child=subprocess.Popen([prep['python'],'-B','-u',row['entry']['path']],stdout=out,stderr=err,start_new_session=True,env=os.environ|{'PYTHONDONTWRITEBYTECODE':'1'})
  record=dict(at=datetime.datetime.now().astimezone().isoformat(),PID=child.pid,sequence=next_sid,seed=1337,entry_sha256=prep['entry_sha256'],original17_complete_required_and_verified=True,scope='local_lossless_storage_only',numeric_execution=False,cross_host_transfer=False,automatic_retry=False);json.dump(record,f,indent=2);f.write('\n')
 print(json.dumps(record))
if __name__=='__main__':main()
