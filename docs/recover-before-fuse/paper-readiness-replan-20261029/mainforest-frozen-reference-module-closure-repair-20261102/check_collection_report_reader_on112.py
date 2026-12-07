from pathlib import Path
import sys,json,hashlib,base64,importlib.util,copy,ast
root=Path(__file__).absolute().parent;source=root/'read_collection_reports_remote.py'
spec=importlib.util.spec_from_file_location('collection_reader_controls',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
entry=root/'collection_task_entry.py';assert hashlib.sha256(entry.read_bytes()).hexdigest()==m.ENTRY
p=dict(task='a'*32,source_task='b'*32,status='completed',script=base64.b64encode(entry.read_bytes()).decode(),plan=dict(entry_sha256=m.ENTRY,source_task='b'*32,scope='mainforest2027_reference_alias_independent_terminal_collection_once',sequences=46,events=7445,factor_rows=225177,semantic_tolerance=[1e-8,1e-8],factor_tolerance=[1e-4,1e-4]),artifacts=[])
m.check_identity(p);checks=['real frozen collection Task source identity matched; no actual Task']
for k,v in [('status','in_progress'),('source_task','a'*32),('task','../bad'),('script',base64.b64encode(b'tamper').decode())]:
 bad=copy.deepcopy(p);bad[k]=v
 try:m.check_identity(bad)
 except AssertionError:checks.append('reject identity '+k)
 else:raise AssertionError('bad identity accepted')
def raw(x):return json.dumps(x,sort_keys=True).encode()
def digest(x):return hashlib.sha256(x).hexdigest()
registered=dict(task_id=p['source_task'],all_registered_artifacts_SHA_verified=True,artifacts=[dict(name='attempt-preservation',bytes=1024,sha256='f'*64)])
archive=dict(all_member_SHA_independently_readback_passed=True,registered_archive_bytes=1024,registered_archive_sha256='f'*64)
accepted=dict(task_id=p['source_task'],supplied_train_mainforest2027_independent_validation_accepted=True,sequences=46,events=7445,factor_rows=225177,original_old_sequences_reused=6,new_independently_paired_sequences=40,semantic_ATOL=1e-8,semantic_RTOL=1e-8,factor_ATOL=1e-4,factor_RTOL=1e-4,full_goal_A_K_accepted=False,paper_performance_complete=False,registered_artifact_receipt_sha256=digest(raw(registered)),all_member_readback_receipt_sha256=digest(raw(archive)))
state=dict(task_id=p['source_task'],stage='complete_supplied_train_scope_accepted',receipt_sha256=digest(raw(accepted)))
result=dict(source_task=p['source_task'],collection_task=p['task'],automatic_retry=False,teacher_modified=False,full46_accepted=True,collector_exit=0,collection_stage='complete_supplied_train_scope_accepted')
files={'independent-collection-result.json':raw(result),'independent-collection-state.json':raw(state),'independent-registered-artifact-readback.json':raw(registered),'independent-metadata-member-readback.json':raw(archive),'independent-accepted-supplied-train-scope.json':raw(accepted)}
proof=m.evaluate_reports(p,files);assert proof['full46_supplied_train_qualified'] is True and proof['full_goal_A_K_accepted'] is False;checks.append('synthetic full registered-receipt SHA chain accepted without A-K upgrade')
for field,value in [('sequences',45),('events',7444),('factor_rows',225176),('original_old_sequences_reused',5),('new_independently_paired_sequences',39),('semantic_ATOL',1e-7),('factor_ATOL',1e-3),('full_goal_A_K_accepted',True),('paper_performance_complete',True),('registered_artifact_receipt_sha256','0'*64),('all_member_readback_receipt_sha256','0'*64)]:
 badfiles=dict(files);a=dict(accepted);a[field]=value;badfiles['independent-accepted-supplied-train-scope.json']=raw(a);s=dict(state);s['receipt_sha256']=digest(raw(a));badfiles['independent-collection-state.json']=raw(s)
 try:m.evaluate_reports(p,badfiles)
 except AssertionError:checks.append('reject final receipt '+field+' even with rebound final-file SHA')
 else:raise AssertionError('bad final receipt accepted')
for key in ('independent-registered-artifact-readback.json','independent-metadata-member-readback.json','independent-collection-state.json'):
 badfiles=dict(files);value=json.loads(badfiles[key]);value['tamper']=True;badfiles[key]=raw(value)
 try:m.evaluate_reports(p,badfiles)
 except AssertionError:checks.append('reject linked evidence tamper '+key)
 else:
  # The state file has no separate expected digest here; its scope fields remain checked.
  assert key=='independent-collection-state.json';checks.append('unbound diagnostic state addition does not change authoritative receipt')
failed=dict(p,status='failed');missing=m.evaluate_reports(failed,{});assert missing['registered_report_count']==0 and missing['all_collection_registered_reports_SHA_verified'] is False and missing['full46_supplied_train_qualified'] is False;checks.append('empty failed attempt preserved without vacuous SHA success')
try:m.evaluate_reports(p,{})
except AssertionError:checks.append('completed Task without result rejected')
else:raise AssertionError('empty completed attempt accepted')
badresult=dict(result,full46_accepted=False);partial=m.evaluate_reports(p,{'independent-collection-result.json':raw(badresult)});assert partial['full46_supplied_train_qualified'] is False;checks.append('preservation-only result cannot become full qualification')
for f in (source,root/'collect_terminal_collection_reports_once.py'):compile(f.read_bytes(),str(f),'exec')
tree=ast.parse((root/'collect_terminal_collection_reports_once.py').read_bytes());assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(k in ast.unparse(n) for k in ['hashlib','tarfile','numpy','torch']) for n in ast.walk(tree));checks.append('Mac readback controller imports no hash/archive/numerical libraries')
report=dict(checks=checks,count=len(checks),reader_bytes=source.stat().st_size,reader_SHA256=digest(source.read_bytes()),controller_bytes=(root/'collect_terminal_collection_reports_once.py').stat().st_size,controller_SHA256=digest((root/'collect_terminal_collection_reports_once.py').read_bytes()),actual_HTTP_downloads=0,actual_collection=False,full46_actual_qualification=False)
(root/'report-reader-software-controls.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
