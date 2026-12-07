"""Read registered native eight-rank outputs once terminal; never mutate or restart a task."""
from pathlib import Path
import json,hashlib,datetime,math,tarfile
import requests
from clearml import Task
from clearml.backend_api.session import Session
N=Path(__file__).resolve().parent
ORIGINAL_RUNTIME=Path('/Volumes/Data/test/recover-before-fuse/SparseCoop-runtime-restoration-20261024')
from validate_native_transport import validate_archive

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def analyze_memory(rows):
 files={r['name']:r for r in rows};result=dict(memory_watch_present='memory-watch' in files,OOM_root_cause_confirmed=False,full_training_admitted=False,teacher_modified=False)
 if 'memory-watch' not in files:return dict(result,evidence_missing='registered memory-watch artifact missing')
 samples=0;first=None;last=None;available=[];swap=[];memory_current=[];oom=[];host_oom=[];max_children=0;max_rss_sum=0;unavailable=0
 def counter(value,key):
  if not isinstance(value,str):return None
  values=dict(line.split() for line in value.splitlines() if len(line.split())==2)
  return int(values[key]) if key in values else None
 with Path(files['memory-watch']['path']).open() as stream:
  for line in stream:
   row=json.loads(line);samples+=1
   if 'sampler_error' in row:unavailable+=1;continue
   if first is None:first=row
   last=row
   mi=row.get('meminfo')
   if isinstance(mi,str):
    values={line.split(':')[0]:int(line.split()[1])*1024 for line in mi.splitlines() if line.startswith(('MemAvailable:','SwapFree:'))}
    if 'MemAvailable' in values:available.append(values['MemAvailable'])
    if 'SwapFree' in values:swap.append(values['SwapFree'])
   if isinstance(row.get('memory_current'),str):
    try:memory_current.append(int(row['memory_current'].strip()))
    except ValueError:pass
   value=counter(row.get('memory_events'),'oom_kill')
   if value is not None:oom.append(value)
   if isinstance(row.get('vmstat'),dict) and 'oom_kill' in row['vmstat']:host_oom.append(row['vmstat']['oom_kill'])
   children=row.get('descendants',[]);max_children=max(max_children,len(children));max_rss_sum=max(max_rss_sum,sum(c['RSS_bytes'] for c in children))
 result.update(samples=samples,sampler_errors=unavailable,first_at=None if first is None else first.get('at'),last_at=None if last is None else last.get('at'),host_MemAvailable_min_bytes=min(available) if available else None,host_SwapFree_min_bytes=min(swap) if swap else None,container_memory_current_max_bytes=max(memory_current) if memory_current else None,container_cgroup_oom_kill_increment=(oom[-1]-oom[0]) if len(oom)>=2 else None,host_oom_kill_increment=(host_oom[-1]-host_oom[0]) if len(host_oom)>=2 else None,max_descendant_count=max_children,max_descendant_RSS_sum_bytes=max_rss_sum,RSS_sum_double_counts_shared_pages=True,cgroup_kill_evidence_observed=len(oom)>=2 and oom[-1]>oom[0],host_counter_alone_does_not_identify_task=True)
 return result

def main():
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--task-id',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 prep=json.loads((N/'release-preparation.json').read_text());t=Task.get_task(task_id=a.task_id);t.reload();assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==prep['bootstrap_sha256']
 if str(t.status) not in ('completed','failed','stopped'):
  print(json.dumps(dict(task_id=t.id,status=str(t.status),terminal=False,artifacts=list(t.artifacts))));return
 out=a.output.resolve();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse').resolve());out.mkdir(exist_ok=False);rows=[]
 for name,a in t.artifacts.items():
  assert '/' not in name and '..' not in name and a.url.startswith('http://10.100.34.118:8081/')
  p=out/(name+('.tar.gz' if name=='partial-or-complete-rank-reports' else ('.jsonl' if name=='memory-watch' else '.json')));h=hashlib.sha256();n=0
  with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as r:
   r.raise_for_status();r.raw.decode_content=False
   with p.open('xb') as f:
    for b in iter(lambda:r.raw.read(1024**2),b''):f.write(b);h.update(b);n+=len(b)
  assert n==a.size and h.hexdigest()==a.hash
  rows.append(dict(name=name,path=str(p),sha256=h.hexdigest(),bytes=n,full_byte_readback_passed=True))
 receipt=dict(task_id=t.id,status=str(t.status),artifacts=rows,full_training_admitted=False,independent_numeric_acceptance=False)
 (out/'readback.json').write_text(json.dumps(receipt,indent=2)+'\n')
 summary=analyze_memory(rows);summary.update(task_id=t.id,status=str(t.status),readback_receipt_sha256=digest(out/'readback.json'));(out/'memory-diagnostic-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 if str(t.status)!='completed':print(json.dumps(dict(task_id=t.id,status=str(t.status),failure_preserved=str(out),automatic_retry=False)));return
 reports={r['name']:r for r in rows};expected={'qualification-result','partial-or-complete-rank-reports','memory-watch'}|{side+'-rank-'+str(i) for side in ['vehicle-side','infrastructure-side'] for i in range(8)}
 assert set(reports)==expected
 result=json.loads(Path(reports['qualification-result']['path']).read_text());assert result.get('memory_watch_incomplete') is not True and summary['samples']>=2
 assert result['eight_card_runtime_qualified'] and result['SM75_native_runtime_loaded'];assert result['full_training_admitted'] is False and result['independent_numeric_acceptance'] is False
 assert result['native_transport_package']==prep['asset']
 assert summary['container_cgroup_oom_kill_increment']==0,'actual cgroupOOM observed or unavailable; do not qualify'
 transport=validate_archive(reports['partial-or-complete-rank-reports']['path'])
 assert transport==result['transport_trace_coverage']
 assert result['public_build_prerequisites_SHA_verified'] is True and result['public_build_prerequisites_sha256']=='f575ef3795b06cc670009879348a3563ee8bdc789e97ae12ffdb8d7c6d5ea727'
 assert result['compiled_libraries'] and all(len(r['sha256'])==64 and r['bytes']>0 for r in result['compiled_libraries'])
 scalar=lambda x:isinstance(x,(float,int)) and not isinstance(x,bool)
 contract_path=ORIGINAL_RUNTIME/'original-full-training-stage-contract-20261024.json'
 assert digest(contract_path)=='b6f9a83acaecc4e09276e07da1f1dbdb9e5511549e0e8afa7ee95b4eba75b5b5'
 contracts={x['side']:x for x in json.loads(contract_path.read_text())['stages']}
 for c in contracts.values():assert digest(ORIGINAL_RUNTIME/'author-source'/c['config'])==c['sha256']
 summary=[]
 for side,budget,clip in [('vehicle-side',23200,25),('infrastructure-side',24800,1)]:
  for i in range(8):
   r=json.loads(Path(reports[side+'-rank-'+str(i)]['path']).read_text());assert r==result[side][i]
   assert r['passed'] and r['rank']==i and r['side']==side and r['world_size']==8 and r['iterations']==1 and r['batch_size']==6 and r['global_batch_size']==48
   assert r['original_loss_scale']==32 and r['original_workers_per_gpu']==24 and r['sampler']=='GroupInBatchSampler'
   assert r['original_budget']['type']=='IterBasedRunner' and r['original_budget']['max_iters']==budget and r['original_grad_clip']['max_norm']==clip
   c=contracts[side]
   assert r['original_optimizer']==c['optimizer'] and r['original_grad_clip']==c['grad_clip']
   assert r['world_size']==c['world_size'] and r['batch_size']==c['per_rank_batch'] and r['global_batch_size']==c['global_batch']
   assert r['original_workers_per_gpu']==c['workers_per_rank'] and r['original_loss_scale']==c['fp16']['loss_scale']
   assert r['optimizer_states']>0 and r['cuda_peak_allocated_bytes']>0
   assert isinstance(r['loss_logs'],dict) and scalar(r['loss_logs'].get('loss')) and math.isfinite(r['loss_logs']['loss'])
   assert all(math.isfinite(x) for x in r['loss_logs'].values() if scalar(x))
   assert r['full_training_admitted'] is False and r['independent_numeric_acceptance'] is False
   summary.append(dict(side=side,rank=i,wall_seconds=r['wall_seconds'],peak_allocated=r['cuda_peak_allocated_bytes'],peak_reserved=r['cuda_peak_reserved_bytes'],CPU_seconds=r['process_cpu_seconds'],RSS_kib=r['max_rss_kib'],optimizer_states=r['optimizer_states']))
 ar=Path(reports['partial-or-complete-rank-reports']['path']);seen=[]
 with tarfile.open(ar) as tar:
  for m in tar:
   if m.isdir():continue
   assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
   seen.append(m.name)
   if m.name.endswith('.json') and Path(m.name).name.startswith('rank-'):
    side=Path(m.name).parts[-2];i=int(Path(m.name).stem.split('-')[-1]);assert hashlib.sha256(tar.extractfile(m).read()).hexdigest()==reports[side+'-rank-'+str(i)]['sha256']
 assert len([n for n in seen if Path(n).name.startswith('rank-') and n.endswith('.json')])==16
 accepted=dict(transport_trace_coverage=transport,model_numeric_reference_parity_claimed=False,lossless_transport_candidate=True,task_id=t.id,original_eight_rank_runtime_qualified=True,original_world_size=8,original_per_rank_batch=6,original_global_batch=48,vehicle_and_infrastructure_ranks=summary,readback_receipt_sha256=digest(out/'readback.json'),full_training_admitted=False,independent_numeric_acceptance=False,remaining=['full training storage peak including cooperative/query export','full native checkpoints and independent metrics','original protocol qualification'])
 (out/'independent-runtime-qualification.json').write_text(json.dumps(accepted,indent=2)+'\n');print(json.dumps(dict(task_id=t.id,runtime_qualified=True,collected=str(out),full_training_admitted=False)))
if __name__=='__main__':main()
