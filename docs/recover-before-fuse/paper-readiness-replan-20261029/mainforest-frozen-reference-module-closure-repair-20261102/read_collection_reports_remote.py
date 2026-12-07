"""112-only registered collection-report SHA and exact final-scope checks."""
from pathlib import Path
import sys,json,base64,hashlib,urllib.request,datetime,shutil,platform
ENTRY='c4527852983c7481dd5ac596f1799777b75870df69eeeb7d507441d2fedab20c'
HOST='http://10.100.34.118:8081/'
def check_identity(p):
 assert p['status'] in ('completed','failed','stopped') and p['task']!=p['source_task']
 for key in ('task','source_task'):assert len(p[key])==32 and all(c in '0123456789abcdef' for c in p[key])
 assert hashlib.sha256(base64.b64decode(p['script'],validate=True)).hexdigest()==ENTRY
 plan=p['plan'];assert plan['entry_sha256']==ENTRY and plan['source_task']==p['source_task'] and plan['scope']=='mainforest2027_reference_alias_independent_terminal_collection_once'
 assert plan['sequences']==46 and plan['events']==7445 and plan['factor_rows']==225177
 assert plan['semantic_tolerance']==[1e-8,1e-8] and plan['factor_tolerance']==[1e-4,1e-4]
 allowed={'independent-'+n for n in ['collection-result.json','collection-resources.json','collector.stdout','collector.stderr','collection-state.json','registered-artifact-readback.json','metadata-member-readback.json','accepted-supplied-train-scope.json']}
 rows=p['artifacts'];assert len(rows)==len({r['name'] for r in rows})
 for r in rows:
  assert r['name'] in allowed and r['url'].startswith(HOST) and type(r['bytes']) is int and r['bytes']>=0
  assert len(r['sha256'])==64 and all(c in '0123456789abcdef' for c in r['sha256'])
def evaluate_reports(p,files):
 if 'independent-collection-result.json' not in files:
  assert p['status'] in ('failed','stopped'),'Completed collection requires its result report'
  return dict(source_task=p['source_task'],collection_task=p['task'],registered_report_count=len(files),collection_result_present=False,all_collection_registered_reports_SHA_verified=bool(files),full46_supplied_train_qualified=False,full_goal_A_K_accepted=False,paper_performance_complete=False)
 result=json.loads(files['independent-collection-result.json'])
 assert result['source_task']==p['source_task'] and result['collection_task']==p['task']
 assert result['automatic_retry'] is False and result['teacher_modified'] is False
 assert type(result['full46_accepted']) is bool
 qualified=result['full46_accepted'] is True
 if qualified:
  assert p['status']=='completed' and result['collector_exit']==0 and result['collection_stage']=='complete_supplied_train_scope_accepted' and 'error_type' not in result
  state=json.loads(files['independent-collection-state.json']);accepted=json.loads(files['independent-accepted-supplied-train-scope.json'])
  archive=json.loads(files['independent-metadata-member-readback.json']);registered=json.loads(files['independent-registered-artifact-readback.json'])
  assert state['task_id']==accepted['task_id']==registered['task_id']==p['source_task']
  assert state['stage']=='complete_supplied_train_scope_accepted' and registered['all_registered_artifacts_SHA_verified'] is True
  assert accepted['supplied_train_mainforest2027_independent_validation_accepted'] is True
  assert accepted['sequences']==46 and accepted['events']==7445 and accepted['factor_rows']==225177
  assert accepted['original_old_sequences_reused']==6 and accepted['new_independently_paired_sequences']==40
  assert accepted['semantic_ATOL']==accepted['semantic_RTOL']==1e-8 and accepted['factor_ATOL']==accepted['factor_RTOL']==1e-4
  assert accepted['full_goal_A_K_accepted'] is False and accepted['paper_performance_complete'] is False
  dig=lambda name:hashlib.sha256(files[name]).hexdigest()
  assert state['receipt_sha256']==dig('independent-accepted-supplied-train-scope.json')
  assert accepted['registered_artifact_receipt_sha256']==dig('independent-registered-artifact-readback.json')
  assert accepted['all_member_readback_receipt_sha256']==dig('independent-metadata-member-readback.json')
  assert archive['all_member_SHA_independently_readback_passed'] is True
  rows={r['name']:r for r in registered['artifacts']};assert archive['registered_archive_sha256']==rows['attempt-preservation']['sha256'] and archive['registered_archive_bytes']==rows['attempt-preservation']['bytes']
 return dict(source_task=p['source_task'],collection_task=p['task'],registered_report_count=len(files),collection_result_present=True,all_collection_registered_reports_SHA_verified=True,full46_supplied_train_qualified=qualified,full_goal_A_K_accepted=False,paper_performance_complete=False)
def main():
 assert platform.system()=='Linux' and not sys.flags.optimize
 p=json.load(sys.stdin);check_identity(p)
 root=Path('/home/lbin/rbf-mainforest-reference-alias-collection-readback-'+p['task']);assert not root.exists()
 assert shutil.disk_usage(root.parent).free>sum(r['bytes'] for r in p['artifacts'])+1024**3
 root.mkdir();files={};rows=[]
 class NoRedirect(urllib.request.HTTPRedirectHandler):
  def redirect_request(self,*a,**k):return None
 opener=urllib.request.build_opener(NoRedirect())
 for r in p['artifacts']:
  target=root/r['name'];h=hashlib.sha256();n=0
  with opener.open(urllib.request.Request(r['url'],headers=p['headers']),timeout=120) as response,target.open('xb') as f:
   assert response.status==200 and response.headers.get('Content-Encoding','identity')=='identity'
   for block in iter(lambda:response.read(4*1024**2),b''):n+=len(block);assert n<=r['bytes'];h.update(block);f.write(block)
  assert n==r['bytes'] and h.hexdigest()==r['sha256'];raw=target.read_bytes();files[r['name']]=raw
  rows.append(dict(name=r['name'],bytes=n,sha256=h.hexdigest(),data=base64.b64encode(raw).decode()))
 proof=evaluate_reports(p,files);proof['at']=datetime.datetime.now().astimezone().isoformat();proof['reader_SHA256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 (root/'report-scope-readback.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(dict(proof=proof,files=rows)))
if __name__=='__main__':main()
