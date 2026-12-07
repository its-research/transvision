"""Full-support nominal timing candidates. Not admitted without formal validator."""
import json,hashlib
from pathlib import Path
from collections import defaultdict
R=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
a=json.loads((R/'paired-support-audit.json').read_bytes());outputs=[]
for s in a['splits']:
 p=Path(s['paired_support_path']);raw=p.read_bytes();assert sha(raw)==s['paired_support_sha256']
 seq=defaultdict(list)
 for line in raw.splitlines():
  r=json.loads(line);seq[r['sequence_id']].append(r)
 for delay in (0,100000,200000):
  events=[];missing=0
  for sid,rows in sorted(seq.items()):
   for i,r in enumerate(rows):
    reference=r['reference_us'];deadline=reference+100000;deliveries=[]
    for side,d in [('vehicle-side',0),('infrastructure-side',delay)]:
     # At most one previous frame can satisfy the frozen age bound.
     eligible=[x for x in rows[max(0,i-1):i+1] if 0<=reference-x['reference_us']<=100000 and x['reference_us']+d<=deadline]
     if not eligible:missing+=1;continue
     x=max(eligible,key=lambda z:z['reference_us'])
     deliveries.append(dict(sequence_id=sid,side=side,frame_id=x['frame_id'],arrival_us=x['reference_us']+d,frame_sha256=x['sources'][side]['frame_sha256']))
    events.append(dict(sequence_id=sid,frame_id=r['frame_id'],reference_us=reference,decision_us=deadline,event_id=f"nominal-10hz:{sid}:{r['frame_id']}",deliveries=sorted(deliveries,key=lambda x:(x['arrival_us'],x['side'],x['frame_id']))))
  assert len(events)==s['paired_frames']
  assert missing==(s['sequences'] if delay==200000 else 0)
  b=b''.join((json.dumps(e,sort_keys=True,separators=(',',':'))+'\n').encode() for e in events)
  p=R/f"{s['split']}-seed3407-delay{delay}us-candidate.jsonl";p.write_bytes(b)
  outputs.append(dict(path=str(p),sha256=sha(b),split=s['split'],cav1_injected_delay_us=delay,events=len(events),missing_source_observations=missing))
doc=Path('docs/recover-before-fuse/v2v4real-nominal-10hz-formal-v1.md')
receipt=dict(protocol_id='v2v4real-nominal-10hz-formal-v1',protocol_document_sha256=sha(doc.read_bytes()),producer_sha256=sha(Path(__file__).read_bytes()),support_audit_sha256=sha((R/'paired-support-audit.json').read_bytes()),outputs=outputs,formal_variant_validator_passed=False,ready_to_launch=False,scientific_acceptance=False,remaining=['Locate and validate frozen machine protocol configuration','Independently compare schedules against original frame mapping','Bind exclusive runtime and qualified resource configuration','Verify full transported cache arrays'])
(R/'schedule-candidates.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
