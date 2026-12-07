from pathlib import Path
import copy,datetime,importlib.util,json,subprocess,sys
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('held',P/'dispatch_native_once.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
checks=[]
def check(name,fn,reject=False):
 try:fn()
 except (AssertionError,KeyError,RuntimeError):
  if not reject:raise
 else:
  if reject:raise AssertionError('did not reject '+name)
 checks.append(dict(name=name,passed=True))
grant=dict(human_approved=True,package_sha256=m.PACKAGE_SHA,package_bytes=92160,destination='http://10.100.34.118:8081',publication_once=True,native_model_retry_once=True,maximum_native_attempts=1,full_training_authorized=False,automatic_retry=False)
check('exact_new_specific_authority',lambda:m.validate_new_authority(grant))
for key,value in [('human_approved',False),('package_sha256','2200ea3fe0f42233cb2ee090c935de3932a01810e0acb3dd9e444896299c0417'),('package_bytes',1),('destination','http://10.100.35.118:8081'),('publication_once',False),('native_model_retry_once',False),('maximum_native_attempts',2),('full_training_authorized',True),('automatic_retry',True)]:
 x=dict(grant);x[key]=value;check('reject_'+key,lambda x=x:m.validate_new_authority(x),True)
now=datetime.datetime.now(datetime.timezone.utc)
workers=[dict(id=w,last_activity_time=now.isoformat(),queues=[dict(id=m.Q8 if w==m.WORKER else m.Q4)],task=None) for w in m.EXPECTED]
check('exact_idle_original_worker_coverage',lambda:m.worker_gate(workers,now))
for label,mutation in [('physical_overlap',lambda x:x[0].update(task={'id':'preserve-live'})),('stale_worker',lambda x:x[0].update(last_activity_time=(now-datetime.timedelta(seconds=181)).isoformat())),('missing_worker',lambda x:x.pop()),('wrong_queue_consumer',lambda x:x.append(dict(id='other:gpu0',queues=[dict(id=m.Q8)])))]:
 x=copy.deepcopy(workers);mutation(x);check('reject_'+label,lambda x=x:m.worker_gate(x,now),True)
for name,flag in [('dispatch_native_once.py','--explicit-original-eight-rank-once-approved'),('publish_native_package_once.py','--explicit-package-publication-approved')]:
 for opts in [[],[flag],['-O',flag]]:
  cmd=[sys.executable,'-B']
  if '-O' in opts:cmd+=['-O'];opts=[x for x in opts if x!='-O']
  r=subprocess.run(cmd+[str(P/name)]+opts,capture_output=True,text=True)
  assert r.returncode!=0 and ('authority' in r.stderr or 'assertions' in r.stderr),r.stderr
  checks.append(dict(name='held_before_network_'+name+str(opts)+str(cmd),passed=True))
assert not any((P/n).exists() for n in ['native-execution-once.json','native-publication-once.json','specific-new-publication-and-model-once-authorization.json'])
result=dict(at=now.isoformat(),all_passed=True,checks=checks,new_publication=False,new_native_attempt=False)
(P/'held-publication-dispatch-controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks))))
