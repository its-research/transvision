from pathlib import Path
import copy,json,tarfile
from report_provenance import validate
P=Path(__file__).resolve().parent
state=json.loads((P/'replacement-submission.json').read_text());count=0;rejections=0
with tarfile.open(P/'preserved-reports.tar.gz') as a:
 for m in a:
  if not (m.isfile() and m.name.startswith('verification/semantic-') and '/' not in m.name[len('verification/'):]):continue
  old=json.loads(a.extractfile(m).read());r=dict(old,all_five_independent_oracles_returned=True,reused_complete_report_from=state['old_task'])
  kw=dict(old_report=old,old_task=state['old_task'],optimized_sha=state['plan']['optimized_sources']['optimized_fresh.py'])
  validate(r,**kw);count+=1
  for key,value in [('database_sha256','wrong'),('reused_complete_report_from','wrong')]:
   bad=copy.deepcopy(r);bad[key]=value
   try:validate(bad,**kw)
   except AssertionError:rejections+=1
   else:raise AssertionError('corruption accepted')
  bad=copy.deepcopy(r);bad['fresh_state']['atol']=1e-4
  try:validate(bad,**kw)
  except AssertionError:rejections+=1
  else:raise AssertionError('relaxed tolerance accepted')
assert count==27 and rejections==81
out=dict(complete_original_reports_checked=count,provenance_corruptions_rejected=rejections,new_runtime_numerical_acceptance=False)
(P/'report-provenance-controls.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
