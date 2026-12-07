"""Strict transport trace coverage; no data/model computation or tolerance change."""
from pathlib import Path
import hashlib,json,tarfile
SIDES=('vehicle-side','infrastructure-side')
RAW_BYTES=6*1*3*544*960*4

def validate_records(traces):
 expected={(side,rank) for side in SIDES for rank in range(8)}
 if set(traces)!=expected:raise ValueError('complete2-side8-rank transport coverage missing')
 summary=[]
 for side in SIDES:
  all_pids=set()
  for rank in range(8):
   rows=traces[(side,rank)]
   if any(x.get('rank')!=rank for x in rows):raise ValueError('transport rank changed')
   begin=[x for x in rows if x.get('phase')=='native_original_loader_iterator_begin']
   workers=[x for x in rows if x.get('phase')=='native_original24_workers_started']
   batches=[x for x in rows if x.get('phase')=='native_complete_batch_transport_verified']
   if len(begin)!=1 or len(workers)!=1 or len(batches)!=1 or len(rows)!=3:raise ValueError('one-step complete trace must have exactly begin/workers/batch')
   if any(begin[0].get(k)!=v for k,v in {'workers':24,'prefetch':2,'batch':6}.items()):raise ValueError('original loader contract differs')
   pids=workers[0].get('worker_pids',[])
   if len(pids)!=24 or any(type(p) is not int or p<=0 for p in pids) or len(set(pids))!=24 or set(pids)&all_pids:raise ValueError('actual24-worker-per-rank identity coverage failed')
   all_pids.update(pids);b=batches[0]
   if b.get('delivered_batches')!=1 or b.get('worker_pid') not in pids or b.get('worker_id') not in range(24):raise ValueError('batch not bound to actual original worker')
   if b.get('worker_transport_rng_unchanged') is not True or b.get('parent_decode_rng_unchanged') is not True:raise ValueError('RNG transport assertion missing')
   for key in ('complete_batch_sha256','worker_rng_sha256'):
    val=b.get(key)
    if type(val) is not str or len(val)!=64 or any(c not in '0123456789abcdef' for c in val):raise ValueError('invalid full batch orRNG digest')
   if b.get('raw_image_bytes')!=RAW_BYTES or type(b.get('wire_image_bytes')) is not int or not 0<b['wire_image_bytes']<=RAW_BYTES:raise ValueError('image extent differs from originalbatch6')
   if not all(type(x.get('memory')) is dict and x['memory'].get('pid') for x in (begin[0],workers[0],b)):raise ValueError('own-memory observation missing')
   summary.append({'side':side,'rank':rank,'workers':24,'batch_sha256':b['complete_batch_sha256'],'raw_bytes':RAW_BYTES,'wire_bytes':b['wire_image_bytes']})
  if len(all_pids)!=192:raise ValueError('actual192-worker-per-side evidence missing')
 return {'complete_transport_coverage':True,'side_rank_records':summary,'workers_per_side':192,'model_numeric_reference_parity_claimed':False,'full_training_admitted':False}

def validate_tree(root):
 root=Path(root);traces={}
 for side in SIDES:
  for rank in range(8):
   p=root/side/('transport-rank-%d.jsonl'%rank)
   if p.is_symlink() or not p.is_file() or p.stat().st_size>4*1024**2:raise ValueError('missing or unbounded trace')
   traces[(side,rank)]=[json.loads(x) for x in p.read_text().splitlines()]
 return validate_records(traces)

def validate_archive(path):
 traces={};seen=set()
 with tarfile.open(path) as archive:
  for m in archive:
   p=Path(m.name)
   if p.is_absolute() or '..' in p.parts or m.issym() or m.islnk():raise ValueError('unsafe original report member')
   if not m.isfile():
    if m.isdir():continue
    raise ValueError('unexpected report member type')
   if p.name.startswith('transport-rank-') and p.suffix=='.jsonl':
    if m.size>4*1024**2 or len(p.parts)!=2:raise ValueError('unbounded or unscoped transport report')
    key=(p.parts[0],int(p.stem[len('transport-rank-'):]))
    if key in seen:raise ValueError('duplicate transport report')
    seen.add(key);traces[key]=[json.loads(x) for x in archive.extractfile(m).read().decode().splitlines()]
 return validate_records(traces)
