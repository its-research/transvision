from pathlib import Path
import ast,copy,datetime,hashlib,json
P=Path('docs/recover-before-fuse/paper-readiness-replan-20261029').resolve();OLD=P/'teacher1337-0029-to0080-current-candidate-handoff-20261030';NEW=P/'teacher1337-0080-to0057-current-candidate-handoff-20261030';NEW.mkdir(exist_ok=False)
def ref(f):f=Path(f).resolve();b=f.read_bytes();return dict(path=str(f),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
s=(OLD/'check_handoff.py').read_text();t=ast.parse(s);lines=s.splitlines(keepends=True);changes=[]
# Simultaneous metadata counts: previous178/3351->current145/3218;
# next145/3218->183/5525. No source SHA substring replacements.
for n in ast.walk(t):
 if isinstance(n,ast.Constant) and type(n.value) is int and n.value in [178,3351,145,3218]:
  start=sum(map(len,lines[:n.lineno-1]))+n.col_offset;end=sum(map(len,lines[:n.end_lineno-1]))+n.end_col_offset;changes.append((start,end,str({178:145,3351:3218,145:183,3218:5525}[n.value])))
for i,j,v in sorted(changes,reverse=True):s=s[:i]+v+s[j:]
s=s.replace('0029','PRED_SEQUENCE_TOKEN').replace('0080','0057').replace('PRED_SEQUENCE_TOKEN','0080')
s=s.replace('99933dbf66e52509c03c05251d4549a8a36bf5a0085bd8b1f5affb4fab7eabbd','ac39da6cd35858f158341df16995bfd9d9815f576cf3dd7ef34eba82da9295ee')
s=s.replace("approval['question_item']","approval['question_item_id']").replace("approval['actual_human_answer']","approval['answer']").replace('call_0d4cd68ce0ee4400973b6afbbb5d518b/0','call_80083b7264664a1fb8fc942845addc25/0')
s=s.replace("assert approval['preserve_existing_tasks'] and approval['no_original_deletion'] and approval['automatic_retry'] is False","assert approval['existing_tasks_modified'] is approval['source_deletion'] is approval['automatic_retry'] is False\n assert approval['predecessor0080_terminal_and_complete_preservation_required'] is True and approval['fresh112_resource_admission_required'] is True\n assert approval['new_CPU_RAM_thread_affinity_or_GPU_limits'] is False")
# Both predecessor and successor must preserve original math under the byte-identity correction.
needle=' current=verify_current_binding(ready)';assert needle in s
s=s.replace(needle,needle+"\n verify_predecessor_source_bridge(ready)")
insert='''
def verify_predecessor_source_bridge(ready):
 approval=json.loads(Path(ready['original_conditional_human_approval']['path']).read_bytes())
 original=approval['predecessor0080_contract'];assert sha(original['path'])==original['sha256']
 old=json.loads(Path(original['path']).read_bytes());new=json.loads(Path(ready['predecessor_contract']['path']).read_bytes())
 a=copy.deepcopy(old);b=copy.deepcopy(new);a.pop('runner');b.pop('runner');assert a==b
 text=Path(ready['original_predecessor_runner']['path']).read_text()
 text=text.replace("assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==7221600256","assert report['source_bytes']==source_files['sequence-0.sqlite']['bytes']==contract['original_database']['bytes']")
 text=text.replace("assert report['output_bytes']==sealed['decoded_bytes']==1620738048","assert report['output_bytes']==sealed['decoded_bytes']==contract['resources']['expected_decoded_scratch_bytes']")
 text=text.replace('max_scratch_bytes=2 * 1024**3',"max_scratch_bytes=contract['resources']['scratch_identity_max_bytes']")
 assert text==Path(ready['current_predecessor_runner']['path']).read_text()
 assert new['sequence_id']=='0080' and new['expected_events']==145 and new['expected_factor_rows']==3218
 assert old['resources']['scratch_identity_max_bytes']==new['resources']['scratch_identity_max_bytes']==2*1024**3
 return dict(original0080grant_same_single_slot_current_three_metadata_guards_only=True,numeric_functions_changed=False)
'''
pos=s.index('\ndef main():');s=s[:pos]+insert+s[pos:];ast.parse(s);(NEW/'check_handoff.py').write_text(s)
original_next=P/'teacher1337-sequence0057-complete-numeric-preparation-20261030';current_next=P/'teacher1337-unused-runner-storage-byte-binding-fix-20261030/sequence0057';original_pred=P/'teacher1337-sequence0080-complete-numeric-preparation-20261030';current_pred=P/'teacher1337-unused-runner-storage-byte-binding-fix-20261030/sequence0080';oldready=json.loads((OLD/'readiness.json').read_bytes())
r=dict(at=datetime.datetime.now().astimezone().isoformat(),entry=ref(NEW/'check_handoff.py'),original_next_contract=ref(original_next/'first0057-complete-cache-candidate-contract.json'),current_next_contract=ref(current_next/'first0057-complete-cache-candidate-contract.json'),original_next_runner=ref(original_next/'run_first0057_complete_cache_candidate.py'),current_next_runner=ref(current_next/'run_first0057_complete_cache_candidate.py'),current_preparation=ref(current_next/'complete-entry-and-collection-preparation.json'),original_conditional_human_approval=ref(original_next/'direct-human-conditional-first0057-once-approval.json'),series_human_approval=oldready['series_human_approval'],predecessor_contract=ref(current_pred/'first0080-complete-cache-candidate-contract.json'),original_predecessor_runner=ref(original_pred/'run_first0080_complete_cache_candidate.py'),current_predecessor_runner=ref(current_pred/'run_first0080_complete_cache_candidate.py'),original_postconditions=oldready['original_postconditions'],predecessor_container_ID='ac39da6cd35858f158341df16995bfd9d9815f576cf3dd7ef34eba82da9295ee',next_sequence='0057',fresh112_resources_still_required=True,new_stage_or_execution_attempts=0,model_inputs_budgets_tolerances_unchanged=True)
(NEW/'readiness.json').write_text(json.dumps(r,indent=2)+'\n');print(str(NEW))
