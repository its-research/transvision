"""Offline archived-validator check through an explicit metadata-only adapter.
Does not modify cache, qualify raw mapping provenance, or authorize replay.
"""
import ast,hashlib,json,tarfile,datetime,types,copy
from pathlib import Path
R=Path(__file__).resolve().parent
B=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-motion-contract-and-9d-bridge-20261006T155046228454Z')
A=Path('/Volumes/Data/test/recover-before-fuse/artifacts/v2v4real-formal-variant-config-recovery-20260929')
sha=lambda b:hashlib.sha256(b).hexdigest()
canonical=lambda v:json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
audit=json.loads((R/'formal-config-and-clock-binding-audit.json').read_bytes())
assert sha((A/'formal-train-projection-source.tar.gz').read_bytes())==audit['source_archive_sha256']
with tarfile.open(A/'formal-train-projection-source.tar.gz') as t:
 src=t.extractfile('transvision/models/event_track_v2x/paper_nominal_clock.py').read()
assert sha(src)==audit['validator_sha256']
# Execute exact archived function bodies with the canonical serializer used by the archive.
tree=ast.parse(src);functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
ns=dict(hashlib=hashlib,json=json,canonical=canonical,NOMINAL_ID='v2v4real-nominal-10hz-formal-v1',PERIOD_US=100000,FORMAL_DELAYS_US=(0,100000,200000))
exec(compile(ast.Module(body=functions,type_ignores=[]),'<archived nominal validator>','exec'),ns)
candidates=json.loads((R/'schedule-candidates.json').read_bytes());support=json.loads((R/'paired-support-audit.json').read_bytes());results=[]
for s in support['splits']:
 root=B/f"{s['split']}-seed3407/cache";mb=(root/'manifest.json').read_bytes();assert sha(mb)==s['manifest_sha256'];manifest=json.loads(mb)
 index={};mapping={}
 for entry in manifest['frames']:
  rb=(root/entry['metadata']['path']).read_bytes();assert sha(rb)==entry['metadata']['sha256'];m=json.loads(rb)
  key=(m['sequence_id'],m['frame_id']);t=m['box_reference_timestamp_us'];assert t%100000==0
  if key in mapping:assert mapping[key]==t//100000
  mapping[key]=t//100000
  index[(key[0],m['side'],key[1])]=(canonical(entry),rb)
 rows=[dict(sequence_id=k[0],frame_id=k[1],frame_index=v) for k,v in sorted(mapping.items())]
 clock=dict(protocol_id=ns['NOMINAL_ID'],period_us=100000,measured=False,mapping=rows,mapping_sha256=sha(canonical(rows)))
 path=R/f"{s['split']}-seed3407-clock-adapter.json";path.write_bytes(canonical(clock)+b'\n')
 # Explicit ephemeral wrapper, never a rewritten source manifest.
 wrapper=types.SimpleNamespace(manifest_json=canonical({'producer':{'clock':clock}}),index=index)
 for item in candidates['outputs']:
  if item['split']!=s['split']:continue
  raw=Path(item['path']).read_bytes();assert sha(raw)==item['sha256'];events=[json.loads(x) for x in raw.splitlines()]
  assert len(events)==len(mapping) and {(e['sequence_id'],e['frame_id']) for e in events}==set(mapping)
  config={'nominal_schedule':dict(remote_delay_us=item['cav1_injected_delay_us'],deadline_us=100000,max_age_us=100000)}
  binding=ns['nominal_run_binding'](wrapper,events,config);assert binding is not None
  bad=copy.deepcopy(events[0]);bad['decision_us']+=1
  try:ns['nominal_run_binding'](wrapper,[bad],config)
  except ValueError:pass
  else:raise AssertionError('validator admitted changed deadline')
  results.append(dict(split=s['split'],delay_us=item['cav1_injected_delay_us'],events=len(events),schedule_sha256=item['sha256'],binding=binding,altered_deadline_rejected=True))
receipt=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),producer_sha256=sha(Path(__file__).read_bytes()),validator_sha256=sha(src),results=results,all_six_full_schedules_match_archived_availability_rules=True,raw_original_frame_mapping_independently_bound=False,runtime_adapter_deployed=False,ready_to_launch=False,scientific_acceptance=False)
(R/'archived-schedule-verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'verified_schedules':len(results),'verified_event_conditions':sum(r['events'] for r in results),'ready_to_launch':False}))
