from pathlib import Path
import sys,json,hashlib,tempfile,copy,socket,subprocess,builtins
from unittest.mock import patch
from types import SimpleNamespace
p=Path('/Users/lbin/transvision/docs/recover-before-fuse/teacher-compact-storage-20261014');sys.path.insert(0,str(p))
import launch_real_virtual_storage_clustered_sha_candidate_ssh112 as e
contract=json.loads(e.CONTRACT.read_bytes());e.verify_contract(contract);cases=[]
def forbidden(*args,**kwargs):raise AssertionError('network or external process not allowed in gate controls')
with tempfile.TemporaryDirectory(prefix='rbf-launch-gates-') as tmp:
 root=Path(tmp)
 with patch.object(socket,'socket',forbidden),patch.object(subprocess,'run',forbidden),patch.object(subprocess,'Popen',forbidden):
  for label,auth in [('missing',None),('consumed_old112',json.loads(e.old_entry.AUTHORIZATION.read_bytes())),('wrong_new_contract',{'approved_retry':True,'authorization_kind':'explicit_user_reply_for_exact_clustered_sha_attempt','user_reply':'synthetic fixture only','contract_sha256':'0'*64,'launcher_sha256':e.digest(Path(e.__file__).read_bytes())})]:
   path=root/(label+'.json')
   if auth is not None:path.write_text(json.dumps(auth))
   with patch.object(e,'AUTHORIZATION',path):
    try:e.main()
    except PermissionError:cases.append({'case':label,'rejected_before_network':True})
    else:raise AssertionError(label+' unexpectedly admitted')
  for key,value in [('RAM_bytes',4*1024**3),('wall_seconds',28800),('swap_bytes',1024),('max_compact_bytes',16*1024**3)]:
   changed=copy.deepcopy(contract);changed['resource_contract'][key]=value
   try:e.verify_contract(changed)
   except AssertionError:cases.append({'case':'resource_drift_'+key,'rejected':True})
   else:raise AssertionError(key+' drift admitted')
  receipt=root/'real-virtual-storage-clustered-sha-candidate-launch-20261016.json';receipt.write_text('preserve')
  with patch.object(e,'authorized_contract',return_value=(contract,{})),patch.object(e,'HERE',root):
   try:e.main()
   except AssertionError as exc:assert 'preserve prior attempt' in str(exc);cases.append({'case':'duplicate_receipt','rejected_before_SDK':True})
   else:raise AssertionError('duplicate launch admitted')
 # This is a tiny synthetic latest-failure fixture, never the real partial DB.
 prior=root/'failed';(prior/'output/qualified').mkdir(parents=True);(prior/'supervision/guard').mkdir(parents=True)
 (prior/'supervision/supervisor-terminal.json').write_text('{"terminal":true}')
 (prior/'supervision/guard/terminal.json').write_text('{"action":"stopped_at_original_wall"}')
 outputs={'qualified/selected-source-cache.json':4,'qualified/compact.sqlite':16,'qualified/compact.sqlite-journal':8}
 for n,size in outputs.items():(prior/'output'/n).write_bytes(b'x'*size)
 latest={'root':str(prior),'supervisor_PID':-1,'guard_PID':-2,'container_id':'synthetic-cid','terminal_files':{n:e.digest((prior/n).read_bytes()) for n in ['supervision/supervisor-terminal.json','supervision/guard/terminal.json']},'preserved_output_file_sizes':outputs}
 state={'Id':'synthetic-cid','State':{'Running':False,'ExitCode':137,'OOMKilled':False}}
 def run_latest(current=state):
  sub=SimpleNamespace(check_output=lambda *a,**k:json.dumps([current]))
  exec(e.LATEST_FAILURE_GUARD,{'contract':{'latest_failed_storage_attempt':latest},'pathlib':__import__('pathlib'),'hashlib':hashlib,'json':json,'subprocess':sub})
 before={str(f.relative_to(prior)):e.digest(f.read_bytes()) for f in prior.rglob('*') if f.is_file()};run_latest();assert before=={str(f.relative_to(prior)):e.digest(f.read_bytes()) for f in prior.rglob('*') if f.is_file()};cases.append({'case':'latest_failure_readonly_preservation','passed':True})
 for label,mutation,restore in [('running',lambda:None,lambda:None),('changed_partial',lambda:(prior/'output/qualified/compact.sqlite').write_bytes(b'changed'),lambda:(prior/'output/qualified/compact.sqlite').write_bytes(b'x'*16)),('missing_journal',lambda:(prior/'output/qualified/compact.sqlite-journal').unlink(),lambda:(prior/'output/qualified/compact.sqlite-journal').write_bytes(b'x'*8)),('extra_output',lambda:(prior/'output/extra').write_text('preserve'),lambda:(prior/'output/extra').unlink())]:
  mutation()
  try:
   altered=copy.deepcopy(state)
   if label=='running':altered['State']['Running']=True
   try:run_latest(altered)
   except AssertionError:cases.append({'case':'latest_failure_'+label,'rejected':True})
   else:raise AssertionError('latest failure drift admitted: '+label)
  finally:restore()
# A failure gate must precede any new destination creation.
deploy=e.programs()[2];assert deploy.index(e.LATEST_FAILURE_GUARD)<deploy.index('root.mkdir()')
assert not e.AUTHORIZATION.exists() and not (p/'real-virtual-storage-clustered-sha-candidate-launch-20261016.json').exists()
report={'status':'passed','cases':cases,'contract_sha256':e.digest(e.CONTRACT.read_bytes()),'launcher_sha256':e.digest(Path(e.__file__).read_bytes()),'program_sha256':contract['program_sha256'],'real_network_used':False,'real_input_read':False,'real_experiment_started':False,'scientific_acceptance':False}
f=p/'clustered-sha-launcher-gate-controls-20261016.json';assert not f.exists();f.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
