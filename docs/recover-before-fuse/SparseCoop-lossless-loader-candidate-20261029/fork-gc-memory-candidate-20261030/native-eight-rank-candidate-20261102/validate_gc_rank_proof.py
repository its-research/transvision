"""Additional GC source/lifecycle evidence; original eight-rank gates remain required."""
from pathlib import Path
import hashlib,json,tarfile
SIDES=('vehicle-side','infrastructure-side')
CPU_TASK='49b7ee412456475d9514b7f78ccbada6'
CPU_PROOF='d161f1e3ce4b0e16edee89e1d275e168e6c6e467619ad90646c76dc4043d3cca'
INITIALIZER='34bc29c469370eb88c8ae4ae9fb6f857a26bc014de92664bb6def26005ddaecc'
GC_SOURCE='a3384a0a41d168ebeb12aa57692a08d692be222e1c498b1ec85a90a50e12e2f9'
LIFECYCLE_SOURCE='28425478e4606acf6ecb315277c86134bf0d07c5ac5c2063ecbb2a8c813a82fb'

def strict(raw):
 def pairs(values):
  out={}
  for k,v in values:assert k not in out,'duplicate evidence key';out[k]=v
  return out
 return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))

def validate_binding(row):
 p=row['gc_fork_binding'];assert p['kind']=='qualified_Linux24worker_GC_lifecycle_native_trial_v1'
 assert p['loader_class']=='GCForkNativeLoader'
 assert p['gc_source_SHA256']==GC_SOURCE and p['lifecycle_source_SHA256']==LIFECYCLE_SOURCE
 assert p['prior_control_task']==CPU_TASK and p['prior_control_proof_SHA256']==CPU_PROOF
 assert p['original_model_loss_optimizer_changed'] is False


def validate_files(files):
 """Validate all16 groups and384 original initializer executions; never sum RSS."""
 parents={};workers={};ranks={}
 for name,raw in files.items():
  path=Path(name);assert not path.is_absolute() and '..' not in path.parts
  if len(path.parts)!=2 or path.parts[0] not in SIDES:continue
  side=path.parts[0];base=path.name
  if base.startswith('gc-parent-rank-') and base.endswith('.json'):
   rank=int(base[len('gc-parent-rank-'):-5]);assert base=='gc-parent-rank-%d.json'%rank;key=(side,rank);assert key not in parents;parents[key]=strict(raw)
  elif base.startswith('gc-worker-rank-') and base.endswith('.json'):
   left,worker=base[len('gc-worker-rank-'):-5].split('-id-');assert left==str(int(left)) and worker==str(int(worker));key=(side,int(left),int(worker));assert key not in workers;workers[key]=strict(raw)
  elif base.startswith('rank-') and base.endswith('.json'):
   rank=int(base[5:-5]);assert base=='rank-%d.json'%rank;key=(side,rank);assert key not in ranks;ranks[key]=strict(raw)
 expected={(s,r) for s in SIDES for r in range(8)}
 assert set(parents)==set(ranks)==expected,'Missing or extra original side/rank evidence'
 assert set(workers)=={(s,r,w) for s,r in expected for w in range(24)},'Require every real original worker'
 known=unknown=0
 for key in sorted(expected):
  side,rank=key;row=ranks[key];assert row['side']==side and type(row['rank']) is int and row['rank']==rank
  assert row['passed'] is True and row['world_size']==8 and row['batch_size']==6 and row['iterations']==1
  validate_binding(row)
  parent=parents[key];assert parent['kind']=='parent_fork_GC_window_closed_v1' and type(parent['rank']) is int and parent['rank']==rank
  assert type(parent['parent_pid']) is int and parent['parent_pid']>0
  before,after=parent['before'],parent['after']
  assert type(before['enabled']) is bool and type(after['enabled']) is bool and before['enabled']==after['enabled']
  assert type(before['frozen_objects']) is int and type(after['frozen_objects']) is int and before['frozen_objects']==after['frozen_objects']==0
  assert before['thresholds']==after['thresholds'] and len(before['thresholds'])==3
  assert type(parent['frozen_count_during_fork']) is int and parent['frozen_count_during_fork']>0 and parent['parent_enabled_and_unfrozen_status_restored'] is True
  assert parent['generation_ages_or_counts_unchanged_not_claimed'] is True
  assert parent['original_workers']==24 and parent['original_prefetch']==2 and parent['original_batch_size']==6
  pids=set()
  for worker in range(24):
   w=workers[(side,rank,worker)];assert w['kind']=='original_initializer_after_inherited_GC_freeze_v1'
   assert type(w['rank']) is int and w['rank']==rank and type(w['worker_id']) is int and w['worker_id']==worker
   assert type(w['pid']) is int and w['pid']>0 and w['pid']!=parent['parent_pid'] and w['pid'] not in pids;pids.add(w['pid'])
   assert w['parent_pid']==parent['parent_pid']
   assert w['original_initializer_keywords']=={'num_workers':24,'rank':rank,'seed':1337}
   assert w['original_initializer_source_sha256']==INITIALIZER
   assert w['GC']['enabled'] is True and type(w['GC']['frozen_objects']) is int and w['GC']['frozen_objects']>0
   digest=w['after_original_initializer_rng_sha256'];assert len(digest)==64 and all(c in '0123456789abcdef' for c in digest)
   memory=w['own_memory'].get('PSS_USS_own_process',{})
   if memory.get('available') is True:
    ident=memory['identity'];assert ident['pid']==w['pid'] and ident['parent_pid']==w['parent_pid']
    assert type(ident['start_ticks']) is int and ident['start_ticks']>0;known+=1
   else:unknown+=1
 return dict(actual_side_rank_groups=16,original_worker_initializations=384,workers_per_rank=24,prefetch=2,batch_per_rank=6,
  original_initializer_and_all_GC_parent_worker_sources_bound=True,parent_GC_flags_thresholds_restored=True,
  worker_memory_known_samples=known,worker_memory_unknown_samples=unknown,
  simultaneous_family_memory_total_proven=False,memory_benefit_proven=False,
  model_reference_numeric_equivalence_claimed=False,full_training_admitted=False,
  original_runtime_and_transport_collector_also_required=True)


def validate_gc_tree(root):
 root=Path(root);files={}
 for side in SIDES:
  for q in (root/side).glob('*.json'):
   if q.name.startswith(('gc-parent-rank-','gc-worker-rank-','rank-')):
    assert not q.is_symlink();files[str(q.relative_to(root))]=q.read_bytes()
 return validate_files(files)


def validate_gc_archive(path):
 files={}
 with tarfile.open(path) as archive:
  for m in archive:
   p=Path(m.name);assert not p.is_absolute() and '..' not in p.parts
   if m.isdir():continue
   assert m.isfile()
   if len(p.parts)==2 and p.parts[0] in SIDES and p.name.startswith(('gc-parent-rank-','gc-worker-rank-','rank-')) and p.suffix=='.json':
    assert 0<m.size<4*1024**2 and m.name not in files;raw=archive.extractfile(m).read();assert len(raw)==m.size;files[m.name]=raw
 return validate_files(files)
