"""Prepare source-bound full180-event retry. Never submits or launches a task."""
from pathlib import Path
import ast,copy,datetime,hashlib,json
P=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse')
ORIGINAL=B/'V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026/unit-0004-bootstrap.py'
OLD_SHA='2767f1cfe5e7e409c42cf00da6051326bb3869fc29f8ae787a9ae9e7adc407ed'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def main():
 assert sha(ORIGINAL)==OLD_SHA
 source=ORIGINAL.read_text();tree=ast.parse(source);assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='PLAN' for x in n.targets));oldplan=ast.literal_eval(assignment.value);plan=copy.deepcopy(oldplan)
 for name,path in [('apply_verified_output_prefilter.py',P/'apply_verified_output_prefilter.py'),('persistent_forest_output_prefilter_candidate.py',P.parent/'persistent_forest_output_prefilter_candidate.py')]:
  text=path.read_text();plan['continuation_files'][name]={'text':text,'sha256':hashlib.sha256(text.encode()).hexdigest()}
 plan['user_authority']='New failed-unit retry is not authorized by event83 control or previous consumed production approval; explicit once-only full-unit authorization parameter required.'
 plan['production_verification_overlay']={'scope':'V2V_unit4_complete180_output_prefilter_retry_once','source':'persistent_forest_output_prefilter_candidate.py','source_sha256':'37ee9698021e1a7001c02b347a2096e92afec93c2af17de7266cec989d1a6efe','original_bootstrap_sha256':OLD_SHA,'original_runtime_archive_sha256':oldplan['runtime_manifest']['runtime_archive_sha256'],'work_cap':65536,'semantic_ATOL_RTOL':[1e-8,1e-8],'factor_ATOL_RTOL':[1e-4,1e-4],'numerical_authority_granted':False,'failed_event84_success_proven':False}
 # Every input, selected original sequence and original continuation file stays exact.
 assert {k:v for k,v in oldplan.items() if k not in ('user_authority','continuation_files')}=={k:v for k,v in plan.items() if k not in ('user_authority','continuation_files','production_verification_overlay')}
 for name,pin in oldplan['continuation_files'].items():assert plan['continuation_files'][name]==pin
 lines=source.splitlines(keepends=True);lines[assignment.lineno-1:assignment.end_lineno]=['PLAN = '+repr(plan)+'\n'];candidate=''.join(lines)
 point=" try:\n  gpu=subprocess.check_output"
 auth=""" try:
  authorization=json.loads(task.get_parameter('Execution/unit4_prefilter_retry_authorization') or 'null')
  assert isinstance(authorization,dict) and authorization.get('approved') is True
  assert authorization.get('scope')=='V2V_unit4_complete180_output_prefilter_retry_once' and authorization.get('execution_count')==1
  assert authorization.get('direct_human_reply') and authorization.get('original_failed_task')=='8e05134bd9fa4b3a88b6e0217b803be2'
  assert authorization.get('candidate_source_sha256')==PLAN['production_verification_overlay']['source_sha256']
  assert authorization.get('bootstrap_sha256')==hashlib.sha256(task.data.script.diff.encode()).hexdigest()
  assert authorization.get('original_units_sha256')==PLAN['continuation_files']['execution-units.json']['sha256']
  authpath=root/'full-unit-retry-authorization.json';authpath.write_text(json.dumps(authorization,indent=2));task.upload_artifact('full-unit-retry-authorization',artifact_object=str(authpath),wait_on_upload=True)
  gpu=subprocess.check_output"""
 assert candidate.count(point)==1;candidate=candidate.replace(point,auth)
 point="  units=support/'execution-units.json';unit=json.loads(units.read_bytes())['units'][PLAN['unit_index']]"
 injection="""  import importlib.util
  overlayspec=importlib.util.spec_from_file_location('declared_output_prefilter_overlay',support/'apply_verified_output_prefilter.py')
  overlay=importlib.util.module_from_spec(overlayspec);overlayspec.loader.exec_module(overlay)
  actual_manifest=root/'runtime-output-prefilter-manifest.json';overlay_receipt=root/'production-runtime-overlay.json'
  overlay.apply(root/'runtime',manifest,support/'persistent_forest_output_prefilter_candidate.py',actual_manifest,overlay_receipt,original_archive_sha256=PLAN['runtime_manifest']['runtime_archive_sha256'])
  manifest=actual_manifest
  task.upload_artifact('production-runtime-overlay',artifact_object=str(overlay_receipt),wait_on_upload=True)
  task.upload_artifact('actual-production-runtime-manifest',artifact_object=str(actual_manifest),wait_on_upload=True)
"""+point
 assert candidate.count(point)==1;candidate=candidate.replace(point,injection)
 parsed=ast.parse(candidate);compile(candidate,'complete-unit4-output-prefilter-bootstrap.py','exec')
 # Removing only declared new nodes restores the entire original main AST.
 originalmain=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main');newmain=copy.deepcopy(next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='main'))
 originaltry=next(n for n in originalmain.body if isinstance(n,ast.Try));newtry=next(n for n in newmain.body if isinstance(n,ast.Try))
 original_start=next(i for i,n in enumerate(newtry.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='gpu' for x in n.targets));newtry.body=newtry.body[original_start:]
 start=next(i for i,n in enumerate(newtry.body) if isinstance(n,ast.Import) and any(x.name=='importlib.util' for x in n.names));end=next(i for i,n in enumerate(newtry.body) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='units' for x in n.targets));assert start<end;del newtry.body[start:end]
 assert ast.dump(originalmain,include_attributes=False)==ast.dump(newmain,include_attributes=False)
 out=P/'complete-unit4-output-prefilter-bootstrap.py'
 with out.open('x') as f:f.write(candidate)
 compact=copy.deepcopy(plan)
 for v in compact['continuation_files'].values():v.pop('text')
 for v in compact['nominal_original_path_assets']:v.pop('base64')
 save(P/'prepared-plan-metadata.json',compact)
 record={'at':datetime.datetime.now().astimezone().isoformat(),'original_bootstrap':str(ORIGINAL),'original_bootstrap_sha256':OLD_SHA,'candidate_bootstrap':str(out),'candidate_bootstrap_sha256':sha(out),'only_runtime_source_changed':'transvision/models/event_track_v2x/persistent_forest.py','all_original_main_AST_restored_after_removing_authorization_and_overlay_nodes':True,'all_original_items_nominal_assets_units_and_original_continuation_sources_identical':True,'original_CUDA_row_gate_runs_before_overlay':True,'original_archive_never_claimed_to_contain_candidate_source':True,'complete_scope':{'unit':4,'events':180,'factor_rows':23040,'work_cap':65536},'execution_device':plan['execution_device'],'source_qualification':'event83 limited control passed; full failed-event and full-sequence consistency unproven','authorization_scope':'V2V_unit4_complete180_output_prefilter_retry_once','authorization_granted':False,'task_submitted':False,'production_replay_started':False,'full81_accepted':False,'teacher_modified':False,'source_data_deleted':False,'automatic_retry':False,'still_required':['Explicit once-only full-unit production retry authorization, not consumed event83 control','Fresh ubuntu26-2 exact physical8 GPU, CPU/RAM/disk and environment qualification','Complete registered archive and every member SHA readback','First84 committed emitted prediction outputs compare with old failure archive; actual budget counters and new source identity retained','Complete six independent checks for actual source chain, semantics1e-8/factors1e-4','Full81 cohort remains required']}
 save(P/'complete-unit4-candidate-preparation.json',record);print(json.dumps({k:record[k] for k in ('candidate_bootstrap_sha256','complete_scope','authorization_granted','task_submitted','all_original_main_AST_restored_after_removing_authorization_and_overlay_nodes')}))
if __name__=='__main__':main()
