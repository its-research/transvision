"""Join only already completed original source reads; Mac transports metadata."""
from pathlib import Path
import json,subprocess,shlex
from clearml import Task
D=Path(__file__).absolute().parent;P=D.parent
G=D/'future17-source-per-rank-explicit-authorization.json'
task=Task.get_task(task_id='da292c8e4a084b689f8b1daedbc42cbd');task.reload();assert str(task.status)=='completed'
payload={'grant':G.read_text(),'rows':[]}
for rank in [1,3,4,5,7]:
 h=P/('canonical-source-rank%d-first-once-20261101'%rank);a=task.artifacts['replay-rank%d'%rank]
 payload['rows'].append({'rank':rank,'stream':(h/'stream-complete.json').read_text(),'complete':(h/'complete-source-only.json').read_text(),'fresh_registry':{'artifact':'replay-rank%d'%rank,'bytes':a.size,'sha256':a.hash,'url':a.url}})
code=r'''
import sys,json,hashlib,datetime
p=json.load(sys.stdin);h=lambda s:hashlib.sha256(s.encode()).hexdigest()
assert h(p['grant'])=='0b91f4723b38e090c0ca1250f38dd3110127ae3280486cb4633da8902d8d4d46'
g=json.loads(p['grant']);assert g['approved'] and g['execution_count_per_rank']==1 and not g['automatic_retry']
seqs=[];out=[];archive_total=0;selected_bytes=0;selected_count=0;archive_files=0
for x in p['rows']:
 rank=x['rank'];s=json.loads(x['stream']);c=json.loads(x['complete']);r=next(v for v in g['rows'] if v['rank']==rank)
 assert s['rank']==c['rank']==rank and s['source_task']==c['source_task']==g['source_task']
 assert c['registered_artifact_before_after_unchanged'] and c['all_original_archive_and_member_SHA_verified']
 assert c['saved_receipt_remote_SHA']['saved_receipt_SHA_verified_on112']
 assert len(x['stream'].encode())==c['saved_receipt_remote_SHA']['bytes'] and h(x['stream'])==c['saved_receipt_remote_SHA']['sha256']
 for before in [c['before'],c['after']]:
  for k in ['artifact','bytes','sha256','url']:assert before[k]==x['fresh_registry'][k]
 f=s['proof']['original_frozen_producer_proof'];assert f['complete_archive_bytes']==x['fresh_registry']['bytes'] and f['complete_archive_sha256']==x['fresh_registry']['sha256']
 assert s['proof']['canonical_registered_source_selected_stream_SHA_passed']
 members=f['selected_members'];expected={f'rank-{rank}/{sid}/{name}' for sid in r['sequences'] for name in ['audit.jsonl','plan.json','predictions.jsonl','receipt.json','resources.json','sequence-0.sqlite','timings.json']}
 assert {v['name'] for v in members}==expected and len(members)==len(expected)
 assert not c['numeric_acceptance'] and not c['Mac_payload_currentness_verified'] and not f['numeric_execution']
 seqs.extend(r['sequences']);archive_total+=f['complete_archive_bytes'];selected_bytes+=sum(v['bytes'] for v in members);selected_count+=len(members);archive_files+=f['all_original_file_members_SHA_passed']
 out.append({'rank':rank,'sequences':r['sequences'],'archive_bytes':f['complete_archive_bytes'],'archive_SHA256':f['complete_archive_sha256'],'receipt_SHA256':h(x['stream']),'started_at':s['started_at'],'finished_at':s['finished_at'],'wall_seconds':s['wall_seconds'],'selected_files':len(members),'all_archive_file_members':f['all_original_file_members_SHA_passed']})
assert len(seqs)==len(set(seqs))==17 and selected_count==119 and archive_total==271571494310 and selected_bytes==233462185534
proof={'kind':'five_canonical_rank_reads_complete_source_only','at':datetime.datetime.now().astimezone().isoformat(),'source_task':g['source_task'],'grant_SHA256':h(p['grant']),'source_groups':out,'selected_sequences':sorted(seqs),'selected_sequence_count':17,'selected_file_count':selected_count,'selected_uncompressed_bytes':selected_bytes,'all_five_complete_archive_bytes':archive_total,'all_archive_file_members_verified':archive_files,'sum_group_wall_seconds':sum(v['wall_seconds'] for v in out),'fresh_registry_rechecks_passed':True,'all_saved_stream_receipts_full_SHA_passed_on112':True,'original_payloads_saved_by_these_attempts':False,'Mac_payload_currentness_verified':False,'new_numeric_acceptance':False,'complete_cohort_or_priority_training_admitted':False,'final_per_sequence_source_numeric_factor_join_still_required':True,'automatic_retry':False}
raw=json.dumps(proof,ensure_ascii=False,indent=2)+'\n';print(json.dumps({'proof_text':raw,'proof_SHA256':h(raw)}))
'''
r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(code)],input=json.dumps(payload),text=True,capture_output=True,timeout=60)
if r.returncode:raise SystemExit(r.stderr)
x=json.loads(r.stdout);f=D/'future17-five-source-groups-complete-20261102.json'
with f.open('x') as dst:dst.write(x['proof_text'])
verify="import sys,json,hashlib;p=json.load(sys.stdin);assert hashlib.sha256(p['text'].encode()).hexdigest()==p['SHA'];print(json.dumps({'saved_aggregate_SHA_verified_on112':True,'SHA256':p['SHA']}))"
v=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(verify)],input=json.dumps({'text':f.read_text(),'SHA':x['proof_SHA256']}),text=True,capture_output=True,timeout=60)
if v.returncode:raise SystemExit(v.stderr)
with (D/'future17-five-source-groups-complete-saved-SHA.json').open('x') as dst:dst.write(v.stdout)
print(v.stdout)
