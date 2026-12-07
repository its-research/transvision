"""Synthetic source/worker/parent tamper controls; no native data/model execution."""
from pathlib import Path
import copy,importlib.util,json,tarfile,io
H=Path(__file__).absolute().parent
s=importlib.util.spec_from_file_location('gc_16rank_fixtures',H/'validate_gc_rank_proof.py');v=importlib.util.module_from_spec(s);s.loader.exec_module(v)
def encode(x):return json.dumps(x,sort_keys=True).encode()
files={}
for side in v.SIDES:
 for rank in range(8):
  parent=1000+rank
  binding=dict(kind='qualified_Linux24worker_GC_lifecycle_native_trial_v1',loader_class='GCForkNativeLoader',gc_source_SHA256=v.GC_SOURCE,lifecycle_source_SHA256=v.LIFECYCLE_SOURCE,prior_control_task=v.CPU_TASK,prior_control_proof_SHA256=v.CPU_PROOF,original_model_loss_optimizer_changed=False)
  files[side+'/rank-%d.json'%rank]=encode(dict(side=side,rank=rank,passed=True,world_size=8,batch_size=6,iterations=1,gc_fork_binding=binding))
  gc=dict(enabled=True,frozen_objects=0,thresholds=[700,10,10])
  files[side+'/gc-parent-rank-%d.json'%rank]=encode(dict(kind='parent_fork_GC_window_closed_v1',rank=rank,parent_pid=parent,before=gc,after=copy.deepcopy(gc),frozen_count_during_fork=100,parent_enabled_and_unfrozen_status_restored=True,generation_ages_or_counts_unchanged_not_claimed=True,original_workers=24,original_prefetch=2,original_batch_size=6))
  for worker in range(24):
   pid=2000+rank*24+worker
   files[side+'/gc-worker-rank-%d-id-%d.json'%(rank,worker)]=encode(dict(kind='original_initializer_after_inherited_GC_freeze_v1',rank=rank,worker_id=worker,pid=pid,parent_pid=parent,original_initializer_keywords=dict(num_workers=24,rank=rank,seed=1337),original_initializer_source_sha256=v.INITIALIZER,GC=dict(enabled=True,frozen_objects=100),after_original_initializer_rng_sha256='a'*64,own_memory={'PSS_USS_own_process':dict(available=True,identity=dict(pid=pid,parent_pid=parent,start_ticks=123))}))
report=v.validate_files(files);assert report['actual_side_rank_groups']==16 and report['original_worker_initializations']==384 and report['worker_memory_known_samples']==384
cases=[dict(case='all16_groups384_workers',passed=True)]
def reject(name,x):
 try:v.validate_files(x)
 except (AssertionError,ValueError,KeyError):cases.append(dict(case=name,rejected=True));return
 raise AssertionError('tamper not rejected: '+name)
def mutate(name,path,keys,value):
 x=dict(files);row=json.loads(x[path]);node=row
 for k in keys[:-1]:node=node[k]
 node[keys[-1]]=value;x[path]=encode(row);reject(name,x)
for path in ['vehicle-side/rank-0.json','vehicle-side/gc-parent-rank-0.json','vehicle-side/gc-worker-rank-0-id-0.json']:
 x=dict(files);del x[path];reject('missing_'+path,x)
worker='vehicle-side/gc-worker-rank-0-id-0.json';parent='vehicle-side/gc-parent-rank-0.json';rank='vehicle-side/rank-0.json'
for keys,val in [(['rank'],False),(['worker_id'],False),(['parent_pid'],999),(['pid'],1000),(['original_initializer_keywords','seed'],1338),(['original_initializer_keywords','num_workers'],23),(['original_initializer_source_sha256'],'b'*64),(['GC','enabled'],False),(['GC','frozen_objects'],0),(['GC','frozen_objects'],True),(['after_original_initializer_rng_sha256'],'bad'),(['own_memory','PSS_USS_own_process','identity','pid'],99)]:mutate('worker_'+'.'.join(keys),worker,keys,val)
for keys,val in [(['rank'],False),(['before','frozen_objects'],1),(['before','frozen_objects'],False),(['after','enabled'],False),(['after','thresholds'],[1,2,3]),(['frozen_count_during_fork'],0),(['frozen_count_during_fork'],True),(['original_workers'],23),(['original_prefetch'],1),(['original_batch_size'],5),(['parent_enabled_and_unfrozen_status_restored'],False),(['generation_ages_or_counts_unchanged_not_claimed'],False)]:mutate('parent_'+'.'.join(keys),parent,keys,val)
for keys,val in [(['passed'],False),(['rank'],False),(['world_size'],4),(['batch_size'],3),(['gc_fork_binding','loader_class'],'NativeAttestedLoader'),(['gc_fork_binding','gc_source_SHA256'],'b'*64),(['gc_fork_binding','lifecycle_source_SHA256'],'c'*64),(['gc_fork_binding','prior_control_task'],'wrong'),(['gc_fork_binding','prior_control_proof_SHA256'],'d'*64),(['gc_fork_binding','original_model_loss_optimizer_changed'],True)]:mutate('rank_'+'.'.join(keys),rank,keys,val)
x=dict(files);x['vehicle-side/gc-worker-rank-0-id-24.json']=x[worker];reject('extra_worker',x)
x=dict(files);x['vehicle-side/gc-parent-rank-00.json']=x.pop(parent);reject('noncanonical_parent_filename',x)
x=dict(files);x['../gc-parent-rank-0.json']=x[parent];reject('path_escape',x)
x=dict(files);row=json.loads(x['vehicle-side/gc-worker-rank-0-id-1.json']);row['pid']=2000;x['vehicle-side/gc-worker-rank-0-id-1.json']=encode(row);reject('duplicate_actual_worker_pid',x)
x=dict(files);row=json.loads(x[worker]);row['own_memory']['PSS_USS_own_process']={'available':False};x[worker]=encode(row);result=v.validate_files(x);assert result['worker_memory_unknown_samples']==1 and result['worker_memory_known_samples']==383 and result['memory_benefit_proven'] is False;cases.append(dict(case='unknown_memory_not_zero_or_false_benefit',passed=True))
print(json.dumps(dict(controls=cases,control_count=len(cases),native_data_or_model_or_optimizer_executed=False,actual192worker_model_qualified=False)))
