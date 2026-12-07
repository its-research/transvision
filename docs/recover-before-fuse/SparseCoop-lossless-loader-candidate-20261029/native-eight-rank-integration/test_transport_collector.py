import copy,io,json,tarfile,tempfile
from pathlib import Path
from validate_native_transport import validate_records,validate_tree,validate_archive,RAW_BYTES,SIDES
P=Path(__file__).resolve().parent
traces={}
for side in SIDES:
 for rank in range(8):
  pids=list(range(1000+rank*24,1000+(rank+1)*24));mem={'pid':100+rank}
  traces[(side,rank)]=[{'phase':'native_original_loader_iterator_begin','rank':rank,'workers':24,'prefetch':2,'batch':6,'memory':mem},{'phase':'native_original24_workers_started','rank':rank,'worker_pids':pids,'memory':mem},{'phase':'native_complete_batch_transport_verified','rank':rank,'delivered_batches':1,'worker_id':0,'worker_pid':pids[0],'worker_transport_rng_unchanged':True,'parent_decode_rng_unchanged':True,'complete_batch_sha256':'a'*64,'worker_rng_sha256':'b'*64,'raw_image_bytes':RAW_BYTES,'wire_image_bytes':RAW_BYTES//2,'memory':mem}]
assert validate_records(traces)['complete_transport_coverage'];cases=[{'case':'full16side_rank192worker_trace_coverage','passed':True}]
mutations=[('missing_rank',lambda x:x.pop((SIDES[0],7))),('changed_batch',lambda x:x[(SIDES[0],0)][0].update(batch=5)),('changed_prefetch',lambda x:x[(SIDES[0],0)][0].update(prefetch=1)),('missing_worker',lambda x:x[(SIDES[0],0)][1]['worker_pids'].pop()),('duplicate_worker',lambda x:x[(SIDES[0],1)][1]['worker_pids'].__setitem__(0,1000)),('missing_delivery',lambda x:x[(SIDES[0],0)].pop()),('false_parent_RNG',lambda x:x[(SIDES[0],0)][2].update(parent_decode_rng_unchanged=False)),('false_worker_RNG',lambda x:x[(SIDES[0],0)][2].update(worker_transport_rng_unchanged=False)),('incomplete_digest',lambda x:x[(SIDES[0],0)][2].update(complete_batch_sha256='a'*63)),('wrong_batch_extent',lambda x:x[(SIDES[0],0)][2].update(raw_image_bytes=RAW_BYTES-4)),('unbound_worker',lambda x:x[(SIDES[0],0)][2].update(worker_pid=900000)),('unbound_rank',lambda x:x[(SIDES[0],0)][2].update(rank=1))]
for name,mutate in mutations:
 v=copy.deepcopy(traces);mutate(v)
 try:validate_records(v)
 except ValueError:cases.append({'case':'reject_'+name,'passed':True})
 else:raise AssertionError(name)
with tempfile.TemporaryDirectory(dir=P,prefix='collector-fixture-') as d:
 root=Path(d)
 for (side,rank),rows in traces.items():
  p=root/side/('transport-rank-%d.jsonl'%rank);p.parent.mkdir(exist_ok=True);p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
 assert validate_tree(root)['complete_transport_coverage']
 archive=root/'test.tar'
 with tarfile.open(archive,'w') as ar:
  for p in sorted(root.glob('*/transport*')):ar.add(p,arcname=str(p.relative_to(root)))
 assert validate_archive(archive)['complete_transport_coverage'];cases.append({'case':'tree_and_tar_identical_coverage','passed':True})
 with tarfile.open(archive,'a') as ar:
  info=tarfile.TarInfo('../untrusted.jsonl');info.size=2;ar.addfile(info,io.BytesIO(b'{}'))
 try:validate_archive(archive)
 except ValueError:cases.append({'case':'reject_unsafe_archive_member','passed':True})
 else:raise AssertionError('unsafe tar accepted')
with (P/'collector-software-controls.json').open('x') as f:json.dump({'scope':'synthetic parser controls only','all_passed':True,'controls':cases,'actual192worker_executed':False},f,indent=2);f.write('\n')
print(json.dumps({'controls':len(cases),'all_passed':True,'actual_model_or192worker_execution':False}))
