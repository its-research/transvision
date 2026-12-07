"""Compare retained first-batch inputs only. Never claim optimizer/whole-task success."""
from pathlib import Path
import datetime,hashlib,json,tarfile
P=Path(__file__).resolve().parent
NEW=P/'bounded-platform-stage-20261030T191340.json'
OLD=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-zero-copy-native-memory-collection-20261030T1751/readback.json')
def ref(p):
 p=Path(p);b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
n=json.loads(NEW.read_bytes());assert n['task_id']=='bee9ce794b6a409da94e810ea7c5529c';current={}
for msg in n['lines']:
 for line in msg.splitlines():
  try:x=json.loads(line)
  except ValueError:continue
  if isinstance(x,dict) and x.get('phase')=='native_complete_batch_transport_verified':
   assert x['rank'] not in current;current[x['rank']]=x
receipt=json.loads(OLD.read_bytes());assert receipt['task_id']=='52442f7a2d8a45ffa88d10acaedd56a0'
pin=next(x for x in receipt['artifacts'] if x['name']=='partial-or-complete-rank-reports');assert ref(pin['path'])=={k:pin[k] for k in ['path','bytes','sha256']}
prior={}
with tarfile.open(pin['path']) as tar:
 for m in tar:
  name=Path(m.name).as_posix()
  assert not Path(name).is_absolute() and '..' not in Path(name).parts
  if m.isfile() and name.startswith('vehicle-side/transport-rank-'):
   for line in tar.extractfile(m).read().decode().splitlines():
    x=json.loads(line)
    if x.get('phase')=='native_complete_batch_transport_verified':
     assert x['rank'] not in prior;prior[x['rank']]=x
assert set(prior)==set(current)==set(range(8))
rows=[]
for rank in range(8):
 a,b=prior[rank],current[rank];keys=['complete_batch_sha256','worker_rng_sha256','raw_image_bytes','wire_image_bytes','delivered_batches']
 equal={k:a[k]==b[k] for k in keys};assert all(equal.values())
 def memory(x):
  mem=x['memory']['PSS_USS_own_process'];return {k:mem.get(k) for k in ['pid','start_ticks','available','PSS_bytes','USS_bytes']}
 rows.append(dict(rank=rank,equal_fields=equal,prior_parent_at_own_batch=memory(a),current_parent_at_own_batch=memory(b)))
result=dict(at=datetime.datetime.now().astimezone().isoformat(),scope='vehicle-side first native batch of all8original ranks only; retained logs interim, not terminal artifacts',prior_terminal_readback=ref(OLD),prior_SHA_checked_archive=pin,current_saved_ClearML_log_observation=ref(NEW),rows=rows,all8_first_complete_batch_and_worker_RNG_exact=True,per_rank_batch=6,actual_model_weight_or_forward_or_optimizer_numeric_parity_claimed=False,eight_rank_runtime_qualified=False,both_sides_complete=False,original192worker_peak_memory_qualified=False,phase_parent_PSS_USS_not_simultaneous_family_peak=True,worker_memory_causality_not_established=True,OOM_fixed=False,new_qualified_sequence_count=0,task_stop_or_restart=0)
output=P/'interim-old-versus-fused-first8batch-source-check.json';output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(all8firstbatch_SHA_and_RNG_equal=True,report=str(output),optimizer_success=False,OOM_fixed=False)))
