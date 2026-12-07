"""Check complete mixed-producer coverage before downloading numerical inputs.
This does not grant target, trajectory, or scientific acceptance.
Callers must independently SHA-read the final receipt, release and registry.
"""
import copy
OLD='75f081a82a3a4d4eb115437c2e27e69c'
NEW='832a23d19dec4ddab3aa07963e5f6b27'
# Exact seed3407 model row coverage from SHA-fixed original independent completion.
EXPECTED_FACTOR_COMPLETION_SHA='d18033a22efe17feb30828ebf8ff272c32c3bf2d77da1e20fc1f2f4244ed40d8'
EXPECTED_FACTOR_ROWS={'0000': 8034, '0001': 5407, '0002': 22292, '0004': 9952, '0005': 11935, '0008': 10295, '0010': 1733, '0016': 3736, '0018': 2823, '0022': 2410, '0023': 1388, '0025': 3790, '0029': 3539, '0030': 2771, '0032': 2337, '0033': 3641, '0034': 2003, '0035': 2029, '0036': 1562, '0037': 4133, '0040': 2544, '0041': 3174, '0047': 3545, '0048': 2428, '0049': 4321, '0050': 3803, '0054': 4581, '0055': 3032, '0056': 4589, '0057': 5336, '0060': 10187, '0062': 6906, '0066': 12765, '0068': 7690, '0070': 4915, '0072': 6387, '0077': 1824, '0078': 619, '0079': 927, '0080': 3193, '0081': 2334, '0082': 1650, '0084': 1534, '0087': 442, '0093': 8701, '0094': 10118}

def validate(receipt,release,events,registered):
 assert receipt['task_id']==NEW and release['new_task']==NEW and release['old_task']==OLD
 assert receipt['failure'] is None and receipt['all_46_sequences_7445_events_completed'] is True
 assert receipt['plan']['handover_old_task']==OLD
 seqs=sorted(events['origin_us_by_sequence']);assert len(seqs)==46 and len(events['events'])==7445
 expected={s:0 for s in seqs}
 for event in events['events']:expected[event['sequence_id']]+=1
 reused={r['sequence_id']:r for r in release['sequences']};assert len(reused)==len(release['sequences'])==11
 assert set(receipt['plan']['handover_reused'])==set(reused)
 for sid,row in reused.items():assert receipt['plan']['handover_reused'][sid]==row and row['source_task']==OLD and row['all_member_bytes_verified']
 storage={r['sequence_id']:r for r in receipt['sequence_storage']}
 assert len(storage)==len(receipt['sequence_storage'])==46 and set(storage)==set(seqs)
 ranks=receipt['ranks'];assert len(ranks)==4 and {r['rank'] for r in ranks}==set(range(4))
 seen=set();rows=[];factor_rows=0
 for rank in ranks:
  rid=rank['rank'];assert rank['all_sequences_completed'] is True
  assert [r['sequence_id'] for r in rank['sequences']]==seqs[rid::4]
  committed=0
  for item in rank['sequences']:
   sid=item['sequence_id'];assert sid not in seen;seen.add(sid)
   assert item['completed'] is True and item['failure'] is None
   assert item['expected_events']==item['committed_events']==expected[sid];committed+=item['committed_events']
   factor=item['factor_parity'];assert factor['expected_rows']==EXPECTED_FACTOR_ROWS[sid];assert factor['full_original_factor_row_numeric_parity'] is True
   assert factor['atol']==factor['rtol']==1e-4 and factor['expected_rows']==factor['committed_rows']
   factor_rows+=factor['committed_rows']
   source=OLD if sid in reused else NEW
   if source==OLD:
    assert item['reused_from_task']==OLD
    original=copy.deepcopy(item);original.pop('reused_from_task');assert original==reused[sid]['sequence_receipt']
    assert storage[sid]==reused[sid]['storage_index']
   else:assert 'reused_from_task' not in item
   index=storage[sid];assert index['task_id']==source and index['rank']==rid and index['remote_full_byte_readback']
   key=f'replay-rank{rid}-sequence{sid}';assert index['artifact']==key
   artifact=registered[source][key]
   assert artifact['sha256']==index['archive_sha256'] and artifact['bytes']==index['archive_bytes']
   rows.append({'sequence_id':sid,'rank':rid,'source_task':source,'artifact':key,'archive_sha256':index['archive_sha256'],'archive_bytes':index['archive_bytes']})
  assert rank['events_committed']==committed
 assert seen==set(seqs) and sum(r['events_committed'] for r in ranks)==7445 and factor_rows==223355
 return {'complete_mixed_source_coverage':True,'sequences':46,'events':7445,'factor_rows':223355,'reused_sequences':11,'new_sequences':35,'rows':rows,'full_archive_member_readback_pending':True,'independent_numeric_acceptance':False,'scientific_acceptance':False}
