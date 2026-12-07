"""Exercise the actual frozen six-oracle aggregator with synthetic oracle data."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime
import hashlib,importlib.util,json,sys,tempfile
P=Path(__file__).resolve().parent;R=Path('/Volumes/Data/test/recover-before-fuse')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
bridge_spec=importlib.util.spec_from_file_location('candidate_bridge_fixture',P/'isolated_trajectory_bridge.py')
bridge_module=importlib.util.module_from_spec(bridge_spec);bridge_spec.loader.exec_module(bridge_module)
folder=R/'source-freezes/rbf-final-refit-teacher-collection-target-admission-v1-20261005';sys.path.insert(0,str(folder))
spec=importlib.util.spec_from_file_location('fixture_frozen_final_teacher',folder/'accept_final_refit_capacity_teacher.py');acceptor=importlib.util.module_from_spec(spec);spec.loader.exec_module(acceptor)
driver,real_refs=acceptor.modules();driver_path=Path(driver.__file__);driver_sha=sha(driver_path)
keys=('all_initial_live_states_and_archived_prefix_counts_reconstructed','all_raw_parent_component_partitions_and_causal_loss_windows_reconstructed','all_candidate_sets_proposal_orders_and_selected_state_transitions_reconstructed','all_raw_probe_root_support_and_exclusive_mass_verified','all_18_features_and_signed_targets_independently_recomputed','all_probe_operations_and_charged_steps_reconstructed')
FAKE=r'''
from pathlib import Path
import argparse,hashlib,json,sys
p=argparse.ArgumentParser()
for n in ('database','database-sha256','contract','contract-sha256','source-manifest-sha256','output'):p.add_argument('--'+n,required=True)
a=p.parse_args();c=json.loads(Path(a.contract).read_text())
if c['mode']=='failure':sys.exit(47)
r=dict(c['target'])
if c['mode']=='bad_event_count':r['events']+=1
if c['mode']=='bad_flag':r['all_probe_operations_and_charged_steps_reconstructed']=False
x={'kind':'original_complete_trajectory_isolated_v1','status':'completed','database_sha256':a.database_sha256,
'contract_sha256':a.contract_sha256,'source_manifest_sha256':a.source_manifest_sha256,
'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'transport_open_count':1,
'oracle_result':r,'original_trajectory_invocations':1,'numerical_tolerances':[1e-8,1e-8]}
with Path(a.output).open('x') as f:json.dump(x,f)
'''
checks=[]
def check(name,fn):fn();checks.append(name)
with tempfile.TemporaryDirectory(prefix='fixture-driver-',dir=P) as temp:
 root=Path(temp);db=root/'fixture-db';db.write_bytes(b'fixture-only');worker=root/'fake-worker.py';worker.write_text(FAKE);ds=sha(db);target={'events':148,'observations':9,**{k:True for k in keys}}
 driver.audit_database=lambda *a,**k:{'events':148}
 driver.causal_database=lambda *a,**k:{'events':148,'observations':9}
 refs={'cache203':SimpleNamespace(verify_database=lambda *a,**k:{'events':148,'rows':9}),
       'fresh':SimpleNamespace(verify_database=lambda *a,**k:{'events':148}),
       'action':SimpleNamespace(verify_database=lambda *a,**k:{'events':148}),
       'trajectory':SimpleNamespace(verify_database=lambda *a,**k:dict(target))}
 admission=object();progress=lambda x:None
 baseline=driver.verify_sequence(db,ds,refs,admission,progress)
 def setup(mode):
  case=root/('case-'+str(len(list(root.glob('case-*')))));case.mkdir();contract=case/'contract.json';contract.write_text(json.dumps({'mode':mode,'target':target}));output=case/'out';output.mkdir()
  return bridge_module.IsolatedTrajectory(refs['trajectory'],database=db,database_sha=ds,contract_path=contract,contract_sha=sha(contract),manifest_sha='synthetic',worker_path=worker,worker_sha=sha(worker),output=output)
 def equivalent():
  b=setup('good');old=refs['trajectory'].verify_database
  with b.install():isolated=driver.verify_sequence(db,ds,refs,admission,progress)
  assert isolated==baseline and b.completed and b.calls==1 and refs['trajectory'].verify_database is old
 check('actual_frozen_aggregator_equal_on_synthetic_oracles',equivalent)
 for mode in ('bad_event_count','bad_flag','failure'):
  def reject(mode=mode):
   b=setup(mode);old=refs['trajectory'].verify_database
   try:
    with b.install():driver.verify_sequence(db,ds,refs,admission,progress)
   except (AssertionError,RuntimeError):pass
   else:raise AssertionError(mode+' passed')
   assert refs['trajectory'].verify_database is old
  check('actual_frozen_aggregator_rejects_'+mode,reject)
assert sha(driver_path)==driver_sha and 'torch' not in sys.modules
out=P/'frozen-driver-synthetic-controls.json'
with out.open('x') as f:json.dump({'at':datetime.now().astimezone().isoformat(),'checks':checks,'all_checks_passed':True,'frozen_aggregator_path':str(driver_path),'frozen_aggregator_sha256':driver_sha,'fixture_only':True,'actual_trajectory_oracle_executed':False,'real_sequence_or_numerical_accepted':False},f,indent=2);f.write('\n')
print(json.dumps({'checks_passed':len(checks),'path':str(out),'sha256':sha(out),'fixture_only':True}))
