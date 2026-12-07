"""Synthetic controls only: verify bridge fail-closed behavior, not science."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
import hashlib,importlib.util,json,sys,tempfile
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('candidate_bridge',P/'isolated_trajectory_bridge.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
FAKE=r'''
from pathlib import Path
import argparse,hashlib,json,sys
p=argparse.ArgumentParser()
for name in ('database','database-sha256','contract','contract-sha256','source-manifest-sha256','output'):p.add_argument('--'+name,required=True)
a=p.parse_args();c=json.loads(Path(a.contract).read_text());mode=c['fixture_mode']
print('RBF_TRAJECTORY_PROGRESS='+json.dumps({'stage':'synthetic','completed_events':1}),flush=True)
if mode=='failure':sys.exit(37)
if mode=='no_result':sys.exit(0)
record={'kind':'original_complete_trajectory_isolated_v1','status':'completed',
'database_sha256':a.database_sha256,'contract_sha256':a.contract_sha256,
'source_manifest_sha256':a.source_manifest_sha256,'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
'transport_open_count':1,'oracle_result':{'events':148,'fixture_only':True},
'original_trajectory_invocations':1,'numerical_tolerances':[1e-8,1e-8]}
if mode=='bad_db':record['database_sha256']='bad'
if mode=='bad_manifest':record['source_manifest_sha256']='bad'
if mode=='bad_worker':record['worker_sha256']='bad'
if mode=='bad_contract':record['contract_sha256']='bad'
if mode=='bad_tolerance':record['numerical_tolerances']=[1e-4,1e-4]
if mode=='zero_opens':record['transport_open_count']=0
if mode=='double_oracle':record['original_trajectory_invocations']=2
if mode=='extra_field':record['unexpected']=True
if mode=='malformed':Path(a.output).write_text('{');sys.exit(0)
with Path(a.output).open('x') as f:json.dump(record,f)
'''
checks=[]
def check(name, fn):
 fn();checks.append(name)
with tempfile.TemporaryDirectory(prefix='fixture-isolation-',dir=P) as temp:
 root=Path(temp);fake=root/'fake_worker.py';fake.write_text(FAKE);db=root/'fixture.sqlite';db.write_bytes(b'synthetic-only')
 def setup(mode):
  d=root/('case-'+str(len(list(root.glob('case-*')))));d.mkdir();contract=d/'contract.json';contract.write_text(json.dumps({'fixture_mode':mode}));output=d/'output';output.mkdir()
  def original(*a,**k):raise AssertionError('must not call fixture original')
  m=SimpleNamespace(verify_database=original)
  bridge=mod.IsolatedTrajectory(m,database=db,database_sha=sha(db),contract_path=contract,contract_sha=sha(contract),manifest_sha='fixture-manifest',worker_path=fake,worker_sha=sha(fake),output=output)
  return m,bridge,original
 def positive():
  m,b,original=setup('good');seen=[]
  with b.install():
   result=m.verify_database(db,sha(db),progress=seen.append)
   assert result=={'events':148,'fixture_only':True} and seen==[{'stage':'synthetic','completed_events':1}]
   assert b.completed and b.calls==1 and b.child_open_count==1
  assert m.verify_database is original
 check('fresh_process_success_and_original_function_restored',positive)
 def mismatch():
  m,b,original=setup('good')
  with b.install():
   try:m.verify_database(db,'bad')
   except ValueError:pass
   else:raise AssertionError('mismatched DB SHA accepted')
  assert m.verify_database is original and not b.completed
 check('database_binding_rejected',mismatch)
 def wrong_path():
  m,b,original=setup('good')
  with b.install():
   try:m.verify_database(root/'elsewhere',sha(db))
   except ValueError:pass
   else:raise AssertionError('mismatched DB path accepted')
  assert m.verify_database is original
 check('database_path_rejected',wrong_path)
 for mode in ('failure','no_result','bad_db','bad_manifest','bad_worker','bad_contract','bad_tolerance','zero_opens','double_oracle','extra_field','malformed'):
  def negative(mode=mode):
   m,b,original=setup(mode)
   with b.install():
    try:m.verify_database(db,sha(db))
    except (RuntimeError,ValueError,json.JSONDecodeError):pass
    else:raise AssertionError(mode+' was accepted')
   assert m.verify_database is original and not b.completed
  check('reject_'+mode,negative)
 def duplicate():
  m,b,original=setup('good')
  with b.install():
   m.verify_database(db,sha(db))
   try:m.verify_database(db,sha(db))
   except ValueError:pass
   else:raise AssertionError('second child accepted')
  assert m.verify_database is original
 check('duplicate_invocation_rejected',duplicate)
 def worker_tamper():
  m,b,original=setup('good');original_bytes=fake.read_bytes();fake.write_bytes(original_bytes+b'\n# tamper\n')
  try:
   with b.install():
    try:m.verify_database(db,sha(db))
    except ValueError:pass
    else:raise AssertionError('worker tamper accepted')
  finally:fake.write_bytes(original_bytes)
  assert m.verify_database is original and not b.completed
 check('worker_sha_tamper_rejected',worker_tamper)
 def contract_tamper():
  m,b,original=setup('good');b.contract_path.write_text('{}')
  with b.install():
   try:m.verify_database(db,sha(db))
   except ValueError:pass
   else:raise AssertionError('contract tamper accepted')
  assert m.verify_database is original and not b.completed
 check('contract_sha_tamper_rejected',contract_tamper)
out=P/'local-synthetic-bridge-controls.json'
with out.open('x') as f:json.dump({'at':datetime.now().astimezone().isoformat(),'checks':checks,'all_checks_passed':True,'fixture_only':True,'original_sequence_executed':False,'Linux_original_oracle_executed':False,'scientific_acceptance':False,'bridge_sha256':sha(P/'isolated_trajectory_bridge.py'),'worker_sha256':sha(P/'trajectory_worker.py')},f,indent=2);f.write('\n')
print(json.dumps({'checks_passed':len(checks),'summary':str(out),'sha256':sha(out),'fixture_only':True}))
