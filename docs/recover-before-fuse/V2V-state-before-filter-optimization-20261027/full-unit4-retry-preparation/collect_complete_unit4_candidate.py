"""Collect every registered artifact, exact overlay identity and full committed prefix.
Production transport and prefix agreement are not six-check numeric acceptance.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
ORIGINAL_COLLECTOR=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/collect_case_candidate.py'
ORIGINAL_COLLECTOR_SHA='ebe49ee4fa53ab38e300fe1c619accb3767666e04694b3025e2fa4d377ca5b59'
BOOTSTRAP_SHA='5811a1d506b11beefbaecca7a6227a59f2a83fe1febae9999a8a5ab06dbc31d6'
ACTUAL_MANIFEST_SHA='dd224176f3a3ddec4ffb7c9e3b2bb4f76c52605df2874af9aaed48d4ee0a0f57'
from compare_original_committed_prefix import sha,compare

def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def main():
 from clearml import Task
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not sys.flags.optimize
 out=a.output.absolute();assert out.is_relative_to(B) and not any(p.is_symlink() for p in (out,*out.parents)) and not out.exists()
 subpath=P/'full-unit4-retry-submission.json';sub=json.loads(subpath.read_bytes());assert sub['unit_index']==4 and sub['source_sha256']==BOOTSTRAP_SHA
 assert sha(ORIGINAL_COLLECTOR)==ORIGINAL_COLLECTOR_SHA
 task=Task.get_task(task_id=sub['task_id']);task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==BOOTSTRAP_SHA
 if str(task.status) not in ('completed','failed','stopped'):
  print(json.dumps({'task':task.id,'status':str(task.status),'collected':False,'automatic_retry':False}));return
 # The unchanged original collector checks registered sizes/SHA and every sealed replay member.
 subprocess.run([sys.executable,str(ORIGINAL_COLLECTOR),'--submission',str(subpath),'--output',str(out)],check=True)
 receipt=json.loads((out/'collection-receipt.json').read_bytes());assert receipt['task']==task.id and receipt['all_registered_artifacts_full_SHA'] is True
 rows=receipt['artifacts'];rehashes={}
 for name,pin in rows.items():
  f=Path(pin['path']);assert f.is_file() and not f.is_symlink() and f.stat().st_size==pin['bytes'] and sha(f)==pin['sha256'];rehashes[name]=pin['sha256']
 save(out/'every-registered-artifact-local-SHA-reread.json',{'task':task.id,'files':rehashes,'all_registered_stream_and_local_SHA_equal':True,'source_deleted':False})
 if receipt['status']!='completed':
  save(out/'failed-attempt-readback-preserved.json',{'task':task.id,'status':receipt['status'],'all_registered_artifacts_SHA_reread':True,'numeric_accepted':False,'automatic_retry':False,'failed_outputs_preserved':True});print('Terminal unsuccessful attempt retained; no retry.');return
 assert receipt['all_replay_members_full_SHA'] is True
 required={'full-unit-retry-authorization','production-runtime-overlay','actual-production-runtime-manifest','complete-unit-seal','complete-unit-result','complete-unit-archive','complete-unit-log'};assert required<=set(rows)
 load=lambda name:json.loads(Path(rows[name]['path']).read_bytes())
 auth=load('full-unit-retry-authorization');assert auth['approved'] is True and auth['scope']=='V2V_unit4_complete180_output_prefilter_retry_once' and auth['execution_count']==1 and auth['direct_human_reply'] and auth['bootstrap_sha256']==BOOTSTRAP_SHA
 actual_manifest=load('actual-production-runtime-manifest');assert rows['actual-production-runtime-manifest']['sha256']==ACTUAL_MANIFEST_SHA
 overlay=load('production-runtime-overlay');assert overlay['actual_runtime_manifest_sha256']==ACTUAL_MANIFEST_SHA and overlay['original_manifest_sha256']=='836d283c0b3562627fa25fe276ea87ca837ab4da4e588e3d74c747179dbe79b4'
 assert overlay['original_source_sha256']=='7a202dcffc1f973385a0351985d613c5bf71c0dc66e675621d0f37f7d3125ceb' and overlay['candidate_source_sha256']=='37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe'
 assert overlay['source_count']==151 and overlay['all_original_runtime_sources_verified_before_overlay'] is True and overlay['all_actual_runtime_sources_verified_after_overlay'] is True and overlay['only_predict_AST_change']['all_other_module_AST_identical'] is True
 assert actual_manifest['verification_overlay']['work_cap']==65536 and actual_manifest['verification_overlay']['model_inputs_budgets_and_tolerances_changed'] is False
 seal=load('complete-unit-seal');result=load('complete-unit-result');assert seal['events']==result['events']==180 and result['archive_remote_readback'] is True
 admission=json.loads((out/'complete-unit-0004/admission.json').read_bytes());assert admission['runtime_manifest_sha256']==ACTUAL_MANIFEST_SHA and admission['units_sha256']==auth['original_units_sha256']
 # Re-read every extracted replay member, not just its compressed transport.
 root=out/'complete-unit-0004/replay'
 for name,pin in seal['files'].items():assert (root/name).stat().st_size==pin['bytes'] and sha(root/name)==pin['sha256']
 prefix=compare(root/'predictions.jsonl',seal['files']['predictions.jsonl']['sha256']);save(out/'original-84-committed-output-prefix-control.json',prefix)
 evidence={'at':datetime.datetime.now().astimezone().isoformat(),'task':task.id,'bootstrap_sha256':BOOTSTRAP_SHA,'actual_runtime_manifest_sha256':ACTUAL_MANIFEST_SHA,'registered_and_all_replay_member_full_SHA_reread':True,'complete_production_events':180,'original_committed_prediction_prefix_byte_exact':prefix['prefix_byte_exact'],'original_committed_prefix_events':84,'prefix_mismatch_ordinals':prefix['mismatch_ordinals'],'source_or_failed_data_deleted':False,'original_work_cap':65536,'complete_six_independent_checks_accepted':False,'full81_accepted':False,'next':'Complete independent raw context,factors,structure,fresh state,output and action checks bound to actual new source identity; preserve1e-8/1e-4'}
 save(out/'candidate-production-readback-and-prefix-assessment.json',evidence);print(json.dumps(evidence))
 assert prefix['prefix_byte_exact'],'Preserve full comparison and investigate changed original committed predictions; no automatic retry'
if __name__=='__main__':main()
