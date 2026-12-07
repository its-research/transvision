"""Build a complete 46-sequence numerical-input manifest after collection.
Only metadata/paths are written. No numerical execution or remote mutations.
"""
from pathlib import Path
import argparse,hashlib,json,tarfile,datetime
from validate_mixed_teacher_receipt import validate,OLD,NEW
P=Path(__file__).resolve().parent

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()

def assemble(metadata,sealed,published_plan,receipt,release,events,registered,bindings,archives):
 assert metadata['task']==sealed['task']==NEW and metadata['status']=='completed'
 assert metadata['coverage']['complete_mixed_source_coverage'] is True
 assert sealed['archive_member_readback_complete']==sealed['exact_serialization_complete']==46
 items={r['sequence']:r for r in sealed['sequences']};assert len(items)==len(sealed['sequences'])==46 and not sealed['not_registered']
 coverage=validate(receipt,release,events,registered)
 assert coverage==metadata['coverage']
 dynamic={'admitted_GPU_UUIDs','cache_relative_root','storage_task_id','handover_reused'}
 assert {k:v for k,v in receipt['plan'].items() if k not in dynamic}=={k:v for k,v in published_plan.items() if k not in dynamic}
 assert published_plan['seed']==3407 and published_plan['world_size']==4
 assert bindings['actual_prefix_before_and_after_native_plan_matched'] is True
 assert set(bindings['expected_runtime_sources_by_producer'])=={OLD,NEW}
 indexes={r['sequence_id']:r for r in receipt['sequence_storage']};rows=[]
 for row in coverage['rows']:
  sid=row['sequence_id'];sealed_row=items[sid]
  assert sealed_row['source_task']==row['source_task'] and sealed_row['rank']==row['rank']
  assert sealed_row['full_member_readback'] is sealed_row['exact_serialization'] is True
  archive=archives[sid];assert archive['archive_sha256']==row['archive_sha256'] and archive['archive_bytes']==row['archive_bytes']
  serialized=archive['serialized_counts'];assert serialized['events']==sum(e['sequence_id']==sid for e in events['events'])
  assert all(type(serialized[k]) is int and serialized[k]>=0 for k in ('events','groups','labels'))
  rows.append(dict(row,storage=indexes[sid],archive_path=archive['archive_path'],serialized_counts=serialized))
 return {'kind':'complete_mixed_teacher_numeric_inputs_v2','collection_task':NEW,'old_source_task':OLD,'published_plan':published_plan,'release':release,'receipt':receipt,'registered':registered,'events':events,'source_bindings':bindings,'rows':rows,'complete_transport_and_serialization_coverage':True,'independent_target_arithmetic_accepted':False,'priority_training_admitted':False}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=P/'mixed-numeric-input-manifest.json');a=ap.parse_args();assert not a.output.exists()
 metadata=json.loads((P/'mixed-source-metadata-readback/collection-state.json').read_bytes());sealed=json.loads((P/'sealed-sequence-readback/collection-state.json').read_bytes())
 if 'coverage' not in metadata or sealed['archive_member_readback_complete']!=46 or sealed['exact_serialization_complete']!=46:
  print(json.dumps({'manifest_created':False,'reason':'Complete final receipt and 46 archive/member/serialization results are required','collected_archives':sealed['archive_member_readback_complete'],'full_teacher_accepted':False}));return
 snapshots={}
 def read(path,pin):
  assert sha(path)==pin;snapshots[str(path)]=pin;return json.loads(path.read_bytes())
 md=P/'mixed-source-metadata-readback';receipt=read(md/'receipt.json',metadata['registered_readbacks']['receipt']['sha256']);release=read(md/'handover-release.json',metadata['registered_readbacks']['handover-release']['sha256'])
 source=read(md/'exclusive-source-manifest.json',metadata['registered_readbacks']['exclusive-source-manifest']['sha256'])
 plan=json.loads((P/'candidate-plan.json').read_bytes());assert plan['bootstrap_sha256']==source['bootstrap_sha256']==sha(P/'teacher3407_hotpath_handover.py')
 for k,pkey in [('original_source','source'),('source_replacements','source_replacements'),('patches','exclusive_patches'),('configuration','configuration')]:assert source[k]==plan[pkey]
 with tarfile.open(P.parent/'preservation-readback/metadata.tar.gz') as t:raw=t.extractfile('events.json').read()
 assert hashlib.sha256(raw).hexdigest()==plan['events']['sha256'] and len(raw)==plan['events']['bytes'];events=json.loads(raw)
 bindings=json.loads((P/'expected-runtime-sources-by-producer.json').read_bytes());controls=json.loads((P/'mixed-native-provenance-controls.json').read_bytes());assert sha(P/'expected-runtime-sources-by-producer.json')==controls['bindings_sha256']
 registered={OLD:{},NEW:{}};archives={};sealed_by={r['sequence']:r for r in sealed['sequences']}
 for row in metadata['coverage']['rows']:
  sid=row['sequence_id'];tid=row['source_task'];key=row['artifact'];local=md/tid;proof=metadata['registered_readbacks'][tid+':'+key]
  storage=read(local/(key+'-storage.json'),proof['storage']['sha256']);byte=read(local/(key+'-byte-readback.json'),proof['producer_byte_readback']['sha256'])
  assert storage['archive_sha256']==byte['sha256']==row['archive_sha256'] and storage['archive_bytes']==byte['bytes']==row['archive_bytes']
  assert byte['task_id']==storage['task_id']==tid and byte['full_remote_byte_readback'] and storage['remote_full_byte_readback']
  registered[tid][key]={'sha256':row['archive_sha256'],'bytes':row['archive_bytes']}
  sr=sealed_by[sid]
  if tid==OLD:
   transport=Path(sr['transport_receipt']);assert sha(transport)==sr['transport_receipt_sha256'];archive=transport.parent/(key+'.tar.gz');serialization=Path(sr['serialization_receipt']);assert sha(serialization)==sr['serialization_receipt_sha256']
  else:
   d=P/'sealed-sequence-readback'/('sequence'+sid);transport=d/'full-sequence-byte-readback.json';archive=d/(key+'.tar.gz');serialization=d/'serialization-check/serialization-receipt.json'
   assert sha(transport)==sr['transport_receipt_sha256'] and sha(serialization)==sr['serialization_receipt_sha256']
  tr=json.loads(transport.read_bytes());ser=json.loads(serialization.read_bytes());assert tr['archive_sha256']==row['archive_sha256'] and tr['archive_bytes']==row['archive_bytes']
  assert ser['producer']==tid and ser['sequence']==sid and ser['independent_serialization']['exact_export_features_and_targets_verified']
  assert archive.is_file() and not archive.is_symlink() and archive.stat().st_size==row['archive_bytes']
  snapshots[str(transport)]=sha(transport);snapshots[str(serialization)]=sha(serialization)
  assert all(ser['export'][k]==ser['independent_serialization'][k] for k in ('events','groups','labels'))
  archives[sid]={'archive_path':str(archive.resolve()),'archive_sha256':row['archive_sha256'],'archive_bytes':row['archive_bytes'],'serialized_counts':{k:ser['export'][k] for k in ('events','groups','labels')}}
 manifest=assemble(metadata,sealed,plan,receipt,release,events,registered,bindings,archives)
 manifest['at']=datetime.datetime.now().astimezone().isoformat();manifest['collected_metadata_snapshots']=snapshots
 entry_controls=json.loads((P/'mixed-numeric-entry-controls.json').read_bytes());manifest['source_expectation_sha256_by_producer']={r['producer']:r['expectation_digest'] for r in entry_controls['real_fixed_runtime_staged_and_imported']}
 manifest['driver_pins']={p.name:sha(p) for p in [P/'validate_mixed_teacher_receipt.py',P/'validate_mixed_native_provenance.py',P/'run_mixed_teacher_numeric.py',Path(__file__)]}
 manifest['assembly_driver_sha256']=sha(Path(__file__))
 with a.output.open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
 print(json.dumps({'manifest_created':True,'sequences':46,'events':7445,'factor_rows':223355,'manifest_sha256':sha(a.output),'numerical_execution':False}))
if __name__=='__main__':main()
