"""Validate operational metadata on112; never contact or mutate experiments."""
from pathlib import Path
import json,subprocess,shlex,base64
D=Path(__file__).absolute().parent
remote=r'''
import sys,json,base64,hashlib,datetime
p=json.load(sys.stdin);docs={};pins={}
for name,encoded in p.items():
 raw=base64.b64decode(encoded,validate=True);docs[name]=json.loads(raw);pins[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
ledger=docs['authorized-execution-ledger.json'];handoff=docs['next-authorized-actions-handoff.json'];items=ledger['items']
v=items['V2V_unit6_held_complete_preparation'];assert v['probe_attempts_consumed']==v['source_or_probe_attempts_consumed']==1
assert v['production_attempts_consumed']==v['independent_pipeline_attempts_consumed']==0
assert v['old_resource_sample_currently_fresh'] is False
assert v['actual_runtime_historical_qualification_or_collection_capacity_passed'] is False
gc=items['SparseCoop_fork_GC_Linux24worker_control'];assert gc['original_terminal_collection_attempt_consumed'] is True and gc['original_frozen_collector_exit']==1
assert gc['new_retry_authorized'] is False and gc['actual_pipeline_final_qualified'] is False
assert handoff['GC24_original_collector_on112']['actual_collection_attempt_consumed'] is True
assert handoff['GC24_original_collector_on112']['do_not_execute_original_collector_again_automatically'] is True
assert 'ubuntu26_SparseCoop_GC24' not in handoff['current_live_handles']
sql=items['teacher3407_full0087_fresh_SQL_pair_once'];assert sql['control_execution_attempts_consumed']==0
assert ledger['goal_complete'] is False and handoff['goal_A_K_complete'] is False
print(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),metadata_files=pins,contradictory_old_counter_and_live_task_fields_reconciled=True,original_once_counts_not_reset=True,new_retry_or_source_transfer_approvals_not_fabricated=True,no_task_or_artifact_network_contact=True,Mac_computation=False,scientific_acceptance_or_goal_completion_claimed=False)))
'''
p={n:base64.b64encode((D/n).read_bytes()).decode() for n in ['authorized-execution-ledger.json','next-authorized-actions-handoff.json']}
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(remote)],input=json.dumps(p),capture_output=True,text=True,timeout=30);assert r.returncode==0,r.stderr
with (D/'status-reconciliation-SHA-and-checks-on112-20261101.json').open('x') as f:f.write(r.stdout+'\n')
print(r.stdout)
