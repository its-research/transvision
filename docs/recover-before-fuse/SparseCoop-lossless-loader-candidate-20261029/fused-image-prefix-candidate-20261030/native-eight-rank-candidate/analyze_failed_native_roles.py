"""Compare collected runs by declared role and stable PID identity; no new execution."""
from pathlib import Path
import datetime,hashlib,json,statistics,tarfile
P=Path(__file__).resolve().parent
BASE=Path('/Volumes/Data/test/recover-before-fuse')
RUNS=[('zero_copy','52442f7a2d8a45ffa88d10acaedd56a0',BASE/'SparseCoop-zero-copy-native-memory-collection-20261030T1751'),('fused_prefix','bee9ce794b6a409da94e810ea7c5529c',BASE/'SparseCoop-fused-prefix-native-failure-collection-20261030T1923')]
def ref(p):
 b=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def dist(values):
 return dict(samples=len(values),minimum_bytes=min(values) if values else None,median_bytes=statistics.median(values) if values else None,maximum_bytes=max(values) if values else None)
def assess(label,task_id,folder):
 receipt=json.loads((folder/'readback.json').read_bytes());assert receipt['task_id']==task_id and receipt['status']=='failed'
 files={r['name']:r for r in receipt['artifacts']};assert set(files)=={'memory-watch','partial-or-complete-rank-reports','qualification-result'}
 for row in files.values():assert ref(Path(row['path']))=={k:row[k] for k in ['path','bytes','sha256']}
 trace={};rank_reports=[]
 with tarfile.open(files['partial-or-complete-rank-reports']['path']) as tar:
  for member in tar:
   name=Path(member.name);assert not name.is_absolute() and '..' not in name.parts
   if not member.isfile():continue
   if name.name.startswith('rank-') and name.suffix=='.json':rank_reports.append(str(name))
   if name.name.startswith('transport-rank-'):
    side=name.parts[0];rank=int(name.stem[len('transport-rank-'):]);trace[side,rank]=[json.loads(x) for x in tar.extractfile(member).read().decode().splitlines()]
 assert set(trace)=={('vehicle-side',i) for i in range(8)}
 workers={};parents={};phases={};first_batches={};times=[]
 for (side,rank),rows in trace.items():
  assert len(rows)==3
  for row in rows:
   stage=row['phase'];mem=row['memory'];parent=mem['pid'];parents[parent]=rank;times.append(row['at_epoch'])
   snap=mem.get('PSS_USS_own_process',{})
   if snap.get('available') and snap.get('USS_bytes') is not None:phases.setdefault(stage,[]).append(snap['USS_bytes'])
   if stage=='native_original24_workers_started':
    assert len(row['worker_pids'])==len(set(row['worker_pids']))==24
    for pid in row['worker_pids']:
     assert pid not in workers;workers[pid]=parent
   if stage=='native_complete_batch_transport_verified':first_batches[str(rank)]={k:row[k] for k in ['complete_batch_sha256','worker_rng_sha256','raw_image_bytes','wire_image_bytes']}
 assert len(workers)==192 and not set(workers)&set(parents)
 sampled={};counts={};parent_observations=[];worker_times=[];unavailable=0;reparented_or_unmatched_worker_samples_excluded=0
 for line in Path(files['memory-watch']['path']).read_text().splitlines():
  row=json.loads(line)
  for child in row.get('descendants',[]):
   mem=child.get('PSS_USS_sample')
   if not isinstance(mem,dict):continue
   if not mem.get('available') or mem.get('USS_bytes') is None:unavailable+=1;continue
   identity=mem['identity'];assert mem['pid']==child['pid']==identity['pid']
   key=identity['pid'],identity['start_ticks'];role='worker' if child['pid'] in workers else ('rank_parent' if child['pid'] in parents else 'other_task_descendant')
   if role=='worker':
    if identity['parent_pid']!=workers[child['pid']]:
     reparented_or_unmatched_worker_samples_excluded+=1;continue
    sampled.setdefault(key,[]).append(mem['USS_bytes']);counts[key]=role;worker_times.append(row['at'])
   if role=='rank_parent':parent_observations.append(mem['USS_bytes'])
 worker_samples=[v for values in sampled.values() for v in values]
 summary=json.loads((folder/'memory-diagnostic-summary.json').read_bytes())
 result=dict(task_id=task_id,label=label,registered_readback=ref(folder/'readback.json'),memory_summary=ref(folder/'memory-diagnostic-summary.json'),actual_workers=192,actual_rank_parents=8,optimizer_completed_rank_report_files=len(rank_reports),only_vehicle_transport_available=True,first_batches=first_batches,parent_own_USS_by_phase={k:dist(v) for k,v in phases.items()},rotating_worker_USS_observations=dist(worker_samples),per_worker_median_USS_distribution=dist([statistics.median(v) for v in sampled.values()]),distinct_stable_worker_PID_identities_sampled=len(sampled),sampled_worker_pids=len({k[0] for k in sampled}),unavailable_PSS_samples=unavailable,reparented_or_unmatched_worker_samples_excluded=reparented_or_unmatched_worker_samples_excluded,first_worker_sample_time=min(worker_times) if worker_times else None,last_worker_sample_time=max(worker_times) if worker_times else None,rotating_rank_parent_USS_observations=dist(parent_observations),actual_task_container_memory_current_peak_bytes=summary['container_memory_current_max_bytes'],actual_task_cgroup_OOM_kill_increment=summary['container_cgroup_oom_kill_increment'],actual_host_OOM_kill_increment=summary['host_oom_kill_increment'],host_MemAvailable_min_bytes=summary['host_MemAvailable_min_bytes'],host_SwapFree_min_bytes=summary['host_SwapFree_min_bytes'],exact_OOM_victim_PID_not_proven=True,nonsimultaneous_PSS_USS_samples_not_summed_or_extrapolated_to_family_peak=True,raw_RSS_sum_not_unique_memory=True)
 return result
rows=[assess(*r) for r in RUNS]
assert rows[0]['first_batches']==rows[1]['first_batches']
result=dict(at=datetime.datetime.now().astimezone().isoformat(),kind='same_original8rank_failed_runs_role_memory_comparison_v1',runs=rows,all8actual_first_batches_and_RNG_byte_exact=True,fused_prefix_alone_did_not_qualify_original192worker_model_step=True,worker_USS_reduction_claimed=False,formal_same_resource_performance_claimed=False,followup_hypotheses=['Parent Python/native allocator state inherited by forked workers and copy-on-write dirty pages; role samples alone do not isolate GC, annotation objects or buffers.','Inspect frozen parent/worker source and determine a fidelity-preserving memory lifecycle control before requesting another diagnostic.'],new_model_or_worker_execution=False,new_native_retry_authorized=False,teacher_modified=False,full_training_admitted=False)
(P/'failed-original-vs-fused-role-memory-assessment.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(runs=[{k:x[k] for k in ['label','optimizer_completed_rank_report_files','sampled_worker_pids','rotating_worker_USS_observations','actual_task_cgroup_OOM_kill_increment','host_MemAvailable_min_bytes','host_SwapFree_min_bytes']} for x in rows],same8firstbatches=True,new_execution=False)))
