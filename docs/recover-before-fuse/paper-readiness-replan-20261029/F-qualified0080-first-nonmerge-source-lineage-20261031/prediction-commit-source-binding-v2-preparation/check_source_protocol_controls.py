"""Synthetic producer-commit/tamper/once gates only; never open actual DB."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('held_source_reader',P/'read_original_lineage_v2_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
digest=m.original_digest();core={'sequence_id':'synthetic','values':[1,2.5,-0.0],'previous_commit_sha256':'0'*64};p=core|{'commit_sha256':digest(core)};a={'prediction_sha256':p['commit_sha256']};checks=[]
raw=json.dumps(p,sort_keys=True,separators=(',',':')).encode();assert m.checked_prediction_commit(raw,a)==p;checks.append('original frozen canonical commit accepted')
assert hashlib.sha256(raw).hexdigest()!=p['commit_sha256'];checks.append('whole envelope SHA kept distinct from internal commit')
assert m.checked_prediction_commit(json.dumps(p,indent=2).encode(),a)==p;checks.append('same commit independent of envelope whitespace')
for name,change in [('payload',lambda p,a:p['values'].__setitem__(0,3)),('internal_commit',lambda p,a:p.update(commit_sha256='0'*64)),('audit_link',lambda p,a:a.update(prediction_sha256='0'*64)),('missing_commit',lambda p,a:p.pop('commit_sha256'))]:
 q,b=copy.deepcopy((p,a));change(q,b)
 try:m.checked_prediction_commit(json.dumps(q).encode(),b)
 except (AssertionError,KeyError):checks.append(name+' rejected')
 else:raise AssertionError('invalid source accepted '+name)
entry_SHA=hashlib.sha256((P/'read_original_lineage_v2_once.py').read_bytes()).hexdigest()
grant=dict(approved=True,direct_human_reply_received=True,scope='F_0080_event9_10_original_source_lineage_readonly_retry_once',entry_SHA=entry_SHA,failed_entry_SHA=m.FAILED_SOURCE_SHA,execution_count=1,sequence='0080',event_ordinals=[9,10],source_report_SHA='ef84c2c08978cacc961549d57cde55c08e511a13e0edf75e4d2c57693dfea488',readonly_existing_reports_and_database=True,no_original_oracle_or_model_or_counterfactual=True,no_tolerance_or_data_change=True,preserve_all_existing_tasks_and_failures=True,automatic_retry=False)
m.validate_once_authority(grant,entry_SHA);checks.append('synthetic exact authority accepted without execution')
for key,val in [('approved',False),('direct_human_reply_received',False),('scope','other'),('entry_SHA','0'*64),('failed_entry_SHA','0'*64),('execution_count',2),('sequence','0002'),('event_ordinals',[10,11]),('source_report_SHA','0'*64),('readonly_existing_reports_and_database',False),('no_original_oracle_or_model_or_counterfactual',False),('no_tolerance_or_data_change',False),('preserve_all_existing_tasks_and_failures',False),('automatic_retry',True)]:
 q=copy.deepcopy(grant);q[key]=val
 try:m.validate_once_authority(q,entry_SHA)
 except AssertionError:checks.append(key+' mismatch rejected')
 else:raise AssertionError('invalid authority accepted '+key)
x=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),candidate_SHA=entry_SHA,original_frozen_digest_source_SHA=m.DIGEST_SOURCE_SHA,real_database_or_report_read=False,new_source_checker_retry=False,state_factor_model_or_counterfactual_calls=0,actual_human_authority_not_supplied=True)
with (P/'source-protocol-and-once-controls.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n')
print(json.dumps(x))
