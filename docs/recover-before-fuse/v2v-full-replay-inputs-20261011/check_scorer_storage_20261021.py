"""Storage-only real byte roundtrips and corruption/ownership controls; no inference."""
import copy,hashlib,json,sys,tarfile,tempfile
from pathlib import Path
from datetime import datetime,timezone
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B))
import scorer_storage_20261021 as s

def main():
 r=json.loads((B/'A100-cache-scorer-terminal-readback-644720b18626441f8949838e9c9729a9.json').read_text())
 archive=r['artifacts']['qualification-outputs'];assert s.digest(archive['path'])==archive['sha256']
 checks=[];measurements=[]
 def reject(name,fn):
  try:fn()
  except (AssertionError,ValueError,EOFError,OSError,UnicodeError):checks.append(name)
  else:raise AssertionError('accepted invalid input: '+name)
 with tempfile.TemporaryDirectory(prefix='scorer-storage-control-',dir='/Volumes/Data/test/recover-before-fuse/monitor-tmp') as tmp:
  root=Path(tmp)
  with tarfile.open(archive['path'],'r|gz') as source:
   for m in source:
    if not m.name.endswith('.jsonl'):continue
    raw=source.extractfile(m).read();pin=r['archive_members'][m.name]
    assert len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256']
    output=root/(str(len(measurements))+'.jsonl.gz')
    with s.open_scores_writer(output) as out:out.write(raw.decode('utf-8'))
    meta=s.score_metadata(output)
    with s.open_verified_scores(output,meta) as f:
     lines=list(f);restored=''.join(lines).encode('utf-8')
    assert restored==raw
    assert [json.loads(line) for line in lines]==[json.loads(line) for line in raw.splitlines()]
    measurements.append(dict(member=m.name,rows=len(lines),original_bytes=len(raw),gzip_bytes=output.stat().st_size,raw_sha256=pin['sha256'],gzip_sha256=meta['sha256']))
  assert len(measurements)==27 and sum(x['rows'] for x in measurements)==11577
  def consume(record):
   with s.open_verified_scores(output,record) as f:f.read()
  for field,bad in [('sha256','0'*64),('uncompressed_sha256','0'*64),('uncompressed_bytes',meta['uncompressed_bytes']+1),('format','unknown'),('path','other.gz')]:
   altered=dict(meta);altered[field]=bad
   reject('reject_'+field,lambda a=altered:consume(a))
  def partial():
   with s.open_verified_scores(output,meta) as f:next(f)
  reject('reject_partially_consumed_stream',partial)
  saved=output.read_bytes();output.write_bytes(saved[:-5]);corrupt=dict(meta,sha256=s.digest(output))
  reject('reject_truncated_gzip',lambda:consume(corrupt));output.write_bytes(saved)
  def fixture(name):
   base=root/name;base.mkdir();specs={}
   for fname in ('cache.tar.gz','payload.tar.gz','training-archive.tar.gz','runtime-dependencies.tar.gz'):
    path=base/fname;path.write_bytes(fname.encode());specs[fname]=dict(bytes=path.stat().st_size,sha256=s.digest(path))
   (base/'weights.pt').write_bytes(b'preserved weights');(base/'failed-result.json').write_text('preserved')
   return base,specs
  base,specs=fixture('ok');ledger=s.release_transport_archives(base,specs)
  assert ledger['released_bytes']==sum(x['bytes'] for x in specs.values())
  assert all(not (base/f).exists() for f in specs)
  assert (base/'weights.pt').read_bytes()==b'preserved weights' and (base/'failed-result.json').read_text()=='preserved'
  assert json.loads((base/'transport-release.json').read_text())==ledger
  checks.append('release_only_four_verified_owned_archives_keep_weights_and_failures')
  for mode in ('bad_hash','extra_name','symlink','existing_ledger'):
   base,specs=fixture(mode)
   if mode=='bad_hash':specs['training-archive.tar.gz']['sha256']='0'*64
   if mode=='extra_name':specs['weights.pt']=specs['cache.tar.gz']
   if mode=='symlink':
    (base/'cache.tar.gz').unlink();(base/'cache.tar.gz').symlink_to(root/'0.jsonl.gz')
   if mode=='existing_ledger':(base/'transport-release.json').write_text('existing')
   reject('release_reject_'+mode,lambda:s.release_transport_archives(base,specs))
   assert all((base/f).exists() for f in ('payload.tar.gz','training-archive.tar.gz','runtime-dependencies.tar.gz'))
  assert s.digest(archive['path'])==archive['sha256']
 result=dict(checked_at=datetime.now(timezone.utc).isoformat(),helper_sha256=s.digest(B/'scorer_storage_20261021.py'),source_archive=archive,
  cases=len(measurements),rows=sum(x['rows'] for x in measurements),original_score_bytes=sum(x['original_bytes'] for x in measurements),
  compressed_score_bytes=sum(x['gzip_bytes'] for x in measurements),all_score_bytes_identical_after_decompression=True,
  controls=checks,controls_passed=len(checks),measurements=measurements,new_model_execution=False,new_scientific_acceptance=False,
  remote_tasks_modified=False,original_registered_artifacts_unchanged=True)
 (B/'scorer-storage-lossless-controls-20261021.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ('measurements','source_archive')}))
if __name__=='__main__':main()
