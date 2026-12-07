"""Advance one source-qualified local storage case only after original17 complete."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,os,shutil,subprocess
HERE=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-local-rank1-six-lossless-storage-preparation-20261031')
MANIFEST=HERE/'six-source-bound-storage-preparation.json'
MANIFEST_SHA='51c8228e99405b9d08ce776f0efe61e3ba32a970f0c4d1ee54753f71f50fcc81'
CONTROLS_SHA='344e4197dc3ee7181741e9dfb8db76cfbe95961995169058e1ba7e11a4286b47'
ORIGINAL_ADVANCER=Path('/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-remaining17-local-storage-preparation-20261030T075419/advance_one_local_storage_once.py')
ORIGINAL_ADVANCER_SHA='9caec4ce3c4f791c8081a59a82853fe1e38ee0cc865776b138d54b53e78d7e76'
READER_PATH='/Volumes/Data/test/recover-before-fuse/local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029/teacher1337-current17-collector-origin-reconciliation-20261031T134616/read_current_storage_index.py'
READER_SHA='b06f209f1712ee309fc12ff9df282f338f31f3754e477a75bc039c7757267e2d'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--execute-one-storage',action='store_true');ap.add_argument('--current17-index-sha256');args=ap.parse_args()
 assert sha(MANIFEST)==MANIFEST_SHA and sha(HERE/'local-source-admission-controls.json')==CONTROLS_SHA
 controls=json.loads((HERE/'local-source-admission-controls.json').read_bytes());assert controls['passed']==21 and controls['actual_storage_attempts_started']==0
 assert sha(ORIGINAL_ADVANCER)==ORIGINAL_ADVANCER_SHA
 spec=importlib.util.spec_from_file_location('unchanged_original_storage_state_helpers',ORIGINAL_ADVANCER);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 # Source-aware final index preserves original terminal/collector gates;
 # changed mount/file identities require the separately collected full byte proof.
 reader=Path(READER_PATH);assert sha(reader)==READER_SHA
 spec2=importlib.util.spec_from_file_location('current_source17_full_byte_index_reader',reader);current=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(current)
 predecessor=current.admit(args.current17_index_sha256)
 if not predecessor['admitted']:
  print(json.dumps(predecessor));return
 manifest=json.loads(MANIFEST.read_bytes());assert len(manifest['entries'])==6 and manifest['original17_storage_must_all_complete_first']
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
