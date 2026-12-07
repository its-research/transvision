"""Bind original seed2027 schedule and raw logits; never claim recovery-state parity."""
import hashlib,json,pathlib,collections,datetime
HERE=pathlib.Path(__file__).resolve().parent
manifest=json.loads((HERE.parent/'seed2027-rerun-acceptance-20261008/original-input-bundle-manifest-20261019.json').read_text())
plan=json.loads((HERE.parent/'recovery-off2027-authorized-restart-20261011/failed-receipt.json').read_text())['plan']
def verified(f):
 p=pathlib.Path(f['original_path']);h=hashlib.sha256();n=0
 with p.open('rb') as stream:
  for b in iter(lambda:stream.read(1024*1024),b''):h.update(b);n+=len(b)
 assert (n,h.hexdigest())==(f['bytes'],f['sha256'])
 return p
spec=next(f for f in manifest['files'] if f['original_path'].endswith('/events.json'))
assert spec['sha256']==plan['events']['sha256'];ep=verified(spec);events=json.loads(ep.read_text());seqs=sorted(events['origin_us_by_sequence']);counts=collections.Counter(e['sequence_id'] for e in events['events']);assert len(seqs)==46 and sum(counts.values())==7445
assignments=[seqs[r::4] for r in range(4)];assert sorted(s for a in assignments for s in a)==seqs
rows=[];pins=[]
for i,expected in enumerate(plan['forward_outputs']):
 f=next(f for f in manifest['files'] if f['original_path'].endswith(f'/predictions-rank{i}.jsonl'))
 assert (f['bytes'],f['sha256'])==(expected['bytes'],expected['sha256']);p=verified(f);pins.append(f)
 with p.open() as stream:
  for line in stream:
   row=json.loads(line)
   if row['sequence_id']=='0002':rows.append(row)
assert [r['row'] for r in rows]==list(range(len(rows)))
assert len({r['node_id'] for r in rows})==len(rows)
for r in rows:
 assert r['context_indices'][-1]==r['row'];assert len(r['logits'])==len(r['context_indices']);assert all(x<r['row'] for x in r['context_indices'][:-1])
target=[e for e in events['events'] if e['sequence_id']=='0002'];assert len(target)==452
out=HERE/'real2027-inputs';out.mkdir(exist_ok=True)
for name,value in [('sequence0002-events.json',target),('sequence0002-frozen-logits.json',rows)]:
 (out/name).write_text(json.dumps(value,separators=(',',':'),sort_keys=True)+'\n')
result={'checked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seed':2027,'original_events_sha256':spec['sha256'],'forward_full_SHA_verified':pins,'world_size':4,'rank_sequences':assignments,'rank_events':[sum(counts[s] for s in a) for a in assignments],'total_sequences':46,'total_events':7445,'slow_sequence':'0002','slow_sequence_rank':next(i for i,a in enumerate(assignments) if '0002'in a),'slow_sequence_events':len(target),'frozen_factor_rows':len(rows),'derived_files':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()},'factor_representation':'raw logits; preserve original log-softmax before comparison','missing':['raw observation binding','causal recovery-off history reconstructed from original events','slow-event baseline/candidate parity and timing'],'replay_accepted':False}
(HERE/'real2027-input-binding.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('forward_full_SHA_verified','rank_sequences')}))
