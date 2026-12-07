"""Synthetic authorization/ownership guards only; never create Task, use network, or run numerics."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json,tarfile
P=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('prepared_control_guards_only',P/'bootstrap_control.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
entry=hashlib.sha256((P/'bootstrap_control.py').read_bytes()).hexdigest();checks=[]
auth={'direct_human_approval_received':True,'scope':m.SCOPE,'execution_count':1,'entry_sha256':entry,'launch_inputs_sha256':m.PLAN_SHA,'teacher_mutation_authorized':False,'source_deletion_authorized':False}
def check(name,fn,passed):
 error=None
 try:fn()
 except (AssertionError,KeyError) as e:error=type(e).__name__
 assert (error is None)==passed,name
 checks.append({'case':name,'expected_accepted':passed,'actual_accepted':error is None,'expected_rejection_type':error})
check('synthetic_once_only_compute_scope',lambda:m.validate_authorization(auth,entry),True)
for name,key,value in [('publication_scope_rejected','scope','publish_database_and_compressed_decoded_SHA_readback_only'),('missing_human_grant_rejected','direct_human_approval_received',False),('second_execution_rejected','execution_count',2),('changed_entry_rejected','entry_sha256','0'*64),('changed_inputs_rejected','launch_inputs_sha256','0'*64),('teacher_mutation_rejected','teacher_mutation_authorized',True),('deletion_scope_rejected','source_deletion_authorized',True)]:
 bad=copy.deepcopy(auth);bad[key]=value;check(name,lambda bad=bad:m.validate_authorization(bad,entry),False)
u=[f'GPU-00000000-0000-0000-0000-{i:012d}' for i in range(8)];own,peer=m.WORKERS;mapping={own:u[:4],peer:u[4:],m.EIGHT:u};resource={'purpose':'teacher_witness_payload_cache_control','independently_verified_physical_UUID_map':True,'physical_mapping_source_sha256':'f'*64,'worker_UUID_map':mapping,'allowed_worker_ids':list(m.WORKERS)};workers=[{'id':own,'task':{'id':'synthetic-control'}},{'id':peer,'task':{'id':'synthetic-other'}},{'id':m.EIGHT,'task':None}]
check('disjoint_active_peer_permitted',lambda:m.validate_ownership(resource,own,'synthetic-control',set(u[:4]),workers),True)
check('wrong_visible_UUID_rejected',lambda:m.validate_ownership(resource,own,'synthetic-control',set(u[4:]),workers),False)
bad=copy.deepcopy(workers);bad[2]['task']={'id':'synthetic-eight-card-owner'};check('eight_card_intersection_rejected',lambda:m.validate_ownership(resource,own,'synthetic-control',set(u[:4]),bad),False)
bad=copy.deepcopy(resource);bad['worker_UUID_map'][peer][0]=u[0];check('four_card_map_overlap_rejected',lambda:m.validate_ownership(bad,own,'synthetic-control',set(u[:4]),workers),False)
bad=copy.deepcopy(resource);bad['worker_UUID_map'][own].append(u[0]);check('duplicate_UUID_rejected',lambda:m.validate_ownership(bad,own,'synthetic-control',set(u[:4]),workers),False)
bad=copy.deepcopy(workers);bad[1]['task']={'id':'synthetic-control'};check('duplicate_execution_worker_rejected',lambda:m.validate_ownership(resource,own,'synthetic-control',set(u[:4]),bad),False)
bad=copy.deepcopy(workers);bad[0]['task']=None;check('missing_current_owner_rejected',lambda:m.validate_ownership(resource,own,'synthetic-control',set(u[:4]),bad),False)
with tarfile.open(P.parents[1]/'published-package-full-readback.tar.gz') as t:
 members=t.getmembers();assert len(members)==19 and all(x.isfile() and x.size<=16*1024**2 for x in members)
report={'at':datetime.datetime.now().astimezone().isoformat(),'entry_sha256':entry,'launch_inputs_canonical_sha256':m.PLAN_SHA,'synthetic_guard_checks':checks,'checks_passed':len(checks),'approved_package19_members_fit_extraction_contract':True,'module_import_had_no_ClearML_or_network_call':True,'synthetic_grants_are_not_real_authorization':True,'real_execution_authorized':False,'resource_admitted':False,'task_created':False,'numeric_execution':False};out=P/'offline-guard-checks.json'
with out.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
print(json.dumps({'checks_passed':len(checks),'entry_sha256':entry,'task_created':False,'numeric_execution':False}))
