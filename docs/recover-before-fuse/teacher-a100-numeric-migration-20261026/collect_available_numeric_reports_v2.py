"""Read-only incremental transport and per-report audit; never declares full46 acceptance."""
from pathlib import Path,PurePosixPath
import argparse,ast,copy,datetime,hashlib,importlib.util,json,shutil,sys,tarfile
P=Path(__file__).resolve().parent
PACKAGE_SHA='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
MANIFEST_SHA='28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04'
TASK_ID='cf529ba944c04448bb371e1b45a98a7c'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(path,value):
 with Path(path).open('x') as f:f.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
def stage_driver(out):
 assert sha(P/'inputs.tar')==PACKAGE_SHA
 stage=out/'driver';stage.mkdir()
 with tarfile.open(P/'inputs.tar') as t:
  for m in t:
   name=PurePosixPath(m.name);assert m.isfile() and len(name.parts)==1
   if m.name.endswith('.py') or m.name=='input-manifest.json':
    with (stage/m.name).open('xb') as f:shutil.copyfileobj(t.extractfile(m),f)
 assert sha(stage/'input-manifest.json')==MANIFEST_SHA
 sys.path.insert(0,str(stage));sp=importlib.util.spec_from_file_location('original_mixed_teacher_join_for_partial_transport',stage/'join_mixed_teacher_numeric.py');mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
 data=mod.read_manifest(stage/'input-manifest.json',MANIFEST_SHA)
 original=next(n for n in ast.parse((stage/'join_mixed_teacher_numeric.py').read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='join')
 is_report_loop=lambda n: isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='r' and isinstance(n.iter,ast.Name) and n.iter.id=='reports'
 loop=next(n for n in original.body if is_report_loop(n))
 # The complete original loop, including every per-report gate and common-reference check, is copied verbatim.
 partial=copy.deepcopy(original);partial.name='check_available_reports_only';end=next(i for i,n in enumerate(partial.body) if is_report_loop(n))
 partial.body=partial.body[:end+1]
 partial.body[0]=ast.parse('assert len(data["rows"])==46 and 0<len(reports)<=46').body[0]
 partial.body+=ast.parse('return {"checked_sequence_ids": sorted(seen), "source_sequence_counts":source_counts, "labels_in_available_reports":labels, "full46_join_passed":False, "priority_training_admitted":False}').body
 derived_loop=next(n for n in partial.body if is_report_loop(n));assert ast.dump(loop,include_attributes=False)==ast.dump(derived_loop,include_attributes=False)
 # The original full join stays untouched and is still the final acceptance gate.
 module=ast.fix_missing_locations(ast.Module(body=[partial],type_ignores=[]));ns=dict(vars(mod));exec(compile(module,'<original-loop-only-partial-transport-audit>','exec'),ns)
 return stage,data,ns['check_available_reports_only'],{'original_joiner_sha256':sha(stage/'join_mixed_teacher_numeric.py'),'original_per_report_loop_AST_sha256':hashlib.sha256(ast.dump(loop,include_attributes=False).encode()).hexdigest(),'all_original_per_report_assertions_unchanged':True,'per_report_assertions':sum(isinstance(n,ast.Assert) for n in ast.walk(loop)),'extracted_loop_iterator':'reports','earlier_preflight_superseded_before_any_live_collection':True,'original_full46_joiner_file_unchanged':True,'partial_validator_cannot_declare_full46_or_training':True}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--preflight-only',action='store_true');a=ap.parse_args();assert not sys.flags.optimize
 out=a.output.absolute();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')) and not any(p.is_symlink() for p in (out,*out.parents));out.mkdir(exist_ok=False)
 stage,data,partial,proof=stage_driver(out);expected={r['sequence_id']:r for r in data['rows']};assert len(expected)==46
 if a.preflight_only:
  result={'at':datetime.datetime.now().astimezone().isoformat(),'source_proof':proof,'manifest_sha256':MANIFEST_SHA,'expected_sequences':46,'ClearML_contacted':False,'numerical_execution':False,'full46_accepted':False};save(out/'preflight.json',result);print(json.dumps(result));return
 import requests
 from clearml import Task
 from clearml.backend_api.session import Session
 submission=json.loads((P/'numeric-submission.json').read_bytes());assert submission['task_id']==TASK_ID
 task=Task.get_task(task_id=TASK_ID);task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==submission['source_sha256']
 artifacts=dict(task.artifacts);names=sorted(n for n in artifacts if n.startswith('independent-targets-'));available={n.removeprefix('independent-targets-') for n in names};assert available<=set(expected)
 records=[];reports=[];downloads={};session=Session()
 def fetch(name):
  artifact=artifacts[name];assert Path(name).name==name and artifact.url.startswith('http://10.100.34.118:8081/')
  dest=out/(name+'.artifact');h=hashlib.sha256();count=0
  with requests.get(artifact.url,headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   with dest.open('xb') as f:
    for b in iter(lambda:response.raw.read(4*1024**2),b''):f.write(b);h.update(b);count+=len(b)
  assert count==artifact.size and h.hexdigest()==artifact.hash and sha(dest)==artifact.hash
  downloads[name]={'path':str(dest),'bytes':count,'sha256':h.hexdigest()};return json.loads(dest.read_bytes())
 for sid in sorted(available):
  assert 'execution-'+sid in artifacts
  execution=fetch('execution-'+sid);assert execution['sequence']==sid and execution['failure'] is None
  report=fetch('independent-targets-'+sid);assert report['sequence_id']==sid
  reports.append(report);records.append({'sequence_id':sid,'path':downloads['independent-targets-'+sid]['path'],'sha256':downloads['independent-targets-'+sid]['sha256']})
 checked=partial(reports,data,MANIFEST_SHA) if reports else {'checked_sequence_ids':[],'full46_join_passed':False,'priority_training_admitted':False}
 for row in downloads.values():assert sha(row['path'])==row['sha256']
 result={'at':datetime.datetime.now().astimezone().isoformat(),'task_id':TASK_ID,'task_status_snapshot':str(task.status),'source_proof':proof,'task_source_sha256':submission['source_sha256'],'manifest_sha256':MANIFEST_SHA,'available_registered_sequences':sorted(available),'missing_sequences':sorted(set(expected)-available),'downloaded_artifacts':downloads,'reports':records,'partial_source_and_per_report_checks':checked,'all_downloaded_SHA_read_back':True,'source_snapshot_may_gain_later_artifacts':True,'original_terminal_collector_and_full46_join_still_required':True,'numeric_or_model_execution':False,'task_mutated':False,'full46_accepted':False,'priority_training_admitted':False}
 save(out/'available-report-collection.json',result);print(json.dumps({'task_status':str(task.status),'available_reports':len(reports),'missing_sequences':46-len(reports),'all_downloaded_SHA_read_back':True,'full46_accepted':False}))
if __name__=='__main__':main()
