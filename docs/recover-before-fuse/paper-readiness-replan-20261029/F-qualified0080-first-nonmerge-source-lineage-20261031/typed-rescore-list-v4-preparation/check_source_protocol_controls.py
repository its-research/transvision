"""Synthetic producer-commit/tamper/once gates only; never open actual DB."""
from pathlib import Path
import copy,datetime,hashlib,importlib.util,json
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('held_source_reader',P/'read_original_lineage_v4_once.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
digest=m.original_digest();core={'sequence_id':'synthetic','values':[1,2.5,-0.0],'previous_commit_sha256':'0'*64};p=core|{'commit_sha256':digest(core)};a={'prediction_sha256':p['commit_sha256']};checks=[]
raw=json.dumps(p,sort_keys=True,separators=(',',':')).encode();assert m.checked_prediction_commit(raw,a)==p;checks.append('original frozen canonical commit accepted')
assert hashlib.sha256(raw).hexdigest()!=p['commit_sha256'];checks.append('whole envelope SHA kept distinct from internal commit')
assert m.checked_prediction_commit(json.dumps(p,indent=2).encode(),a)==p;checks.append('same commit independent of envelope whitespace')
for name,change in [('payload',lambda p,a:p['values'].__setitem__(0,3)),('internal_commit',lambda p,a:p.update(commit_sha256='0'*64)),('audit_link',lambda p,a:a.update(prediction_sha256='0'*64)),('missing_commit',lambda p,a:p.pop('commit_sha256'))]:
 q,b=copy.deepcopy((p,a));change(q,b)
 try:m.checked_prediction_commit(json.dumps(q).encode(),b)
 except (AssertionError,KeyError):checks.append(name+' rejected')
 else:raise AssertionError('invalid source accepted '+name)
entry_SHA=hashlib.sha256((P/'read_original_lineage_v4_once.py').read_bytes()).hexdigest()
grant=dict(approved=True,direct_human_reply_received=True,scope='F_0080_event9_10_original_source_lineage_typed_rescore_list_once',entry_SHA=entry_SHA,failed_entry_SHA=m.FAILED_SOURCE_SHA,execution_count=1,sequence='0080',event_ordinals=[9,10],source_report_SHA='ef84c2c08978cacc961549d57cde55c08e511a13e0edf75e4d2c57693dfea488',readonly_existing_reports_and_database=True,no_original_oracle_or_model_or_counterfactual=True,no_tolerance_or_data_change=True,preserve_all_existing_tasks_and_failures=True,automatic_retry=False,complete_database_byte_SHA_read_authorized=True,database_bytes=1087537152)
m.validate_once_authority(grant,entry_SHA);checks.append('synthetic exact authority accepted without execution')
for key,val in [('approved',False),('direct_human_reply_received',False),('scope','other'),('entry_SHA','0'*64),('failed_entry_SHA','0'*64),('execution_count',2),('sequence','0002'),('event_ordinals',[10,11]),('source_report_SHA','0'*64),('readonly_existing_reports_and_database',False),('no_original_oracle_or_model_or_counterfactual',False),('no_tolerance_or_data_change',False),('preserve_all_existing_tasks_and_failures',False),('automatic_retry',True),('complete_database_byte_SHA_read_authorized',False),('database_bytes',1)]:
 q=copy.deepcopy(grant);q[key]=val
 try:m.validate_once_authority(q,entry_SHA)
 except AssertionError:checks.append(key+' mismatch rejected')
 else:raise AssertionError('invalid authority accepted '+key)
import tempfile
with tempfile.TemporaryDirectory(prefix='synthetic-sha-',dir=P) as d:
 f=Path(d)/'synthetic.bin';f.write_bytes(b'synthetic-only-original-content')
 original=m.identity(f);original[0]+=1;digest=hashlib.sha256(f.read_bytes()).hexdigest()
 q=m.rebind_original_database(f,original,digest);assert q['device_number_changed'] and q['full_SHA_matches_original_qualified_compact'];checks.append('only device id change accepted with complete matching content SHA')
 for label,index in [('inode',1),('size',2),('mtime',3),('ctime',4)]:
  bad=list(original);bad[index]+=1
  try:m.rebind_original_database(f,bad,digest)
  except AssertionError:checks.append(label+' change rejected')
  else:raise AssertionError(label)
 try:m.rebind_original_database(f,original,'0'*64)
 except AssertionError:checks.append('wrong full content SHA rejected')
 else:raise AssertionError('wrong SHA')
 real=m.identity;calls=[0]
 def mutated(path):
  v=real(path);calls[0]+=1
  if calls[0]>1:v[-1]+=1
  return v
 m.identity=mutated
 try:m.rebind_original_database(f,original,digest)
 except AssertionError:checks.append('change during full byte read rejected')
 else:raise AssertionError('mid-read change')
 finally:m.identity=real
m.validate_empty_rescore_lists({'rescored_rows':[]},{'rescored_rows':[]});checks.append('original empty JSON row lists accepted')
for value in (0,None,False,(),{},[1],[['row',1]]):
 try:m.validate_empty_rescore_lists({'rescored_rows':[]},{'rescored_rows':value})
 except AssertionError:checks.append('non-list or nonempty rescore value rejected '+repr(value))
 else:raise AssertionError('invalid rescore value accepted')
x=dict(at=datetime.datetime.now().astimezone().isoformat(),checks=checks,passed=len(checks),candidate_SHA=entry_SHA,original_frozen_digest_source_SHA=m.DIGEST_SOURCE_SHA,real_database_or_report_read=False,new_source_checker_retry=False,state_factor_model_or_counterfactual_calls=0,actual_human_authority_not_supplied=True)
with (P/'source-protocol-and-once-controls.json').open('x') as f:json.dump(x,f,indent=2);f.write('\n')
print(json.dumps(x))
