"""Synthetic scheduling/admission controls; never call real experiment code."""
from pathlib import Path
import importlib.util,threading,time,copy,json,hashlib,datetime
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('future_drain_scheduler',HERE/'scheduler.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
args=dict(requested=24,visible_CPUs=112,quota_chain=['max 100000'],quota_visibility_complete=True,available_CPU_budget=32,available_RAM=128*1024**3,per_sequence_RAM_reserve=2*1024**3,available_disk=2*1024**4,retained_disk_reserve=455*1024**3,per_sequence_disk_peak=6*1024**3)
assert m.admitted_width(**args)['width']==24;checks.append('observed resource budget admits prospective24; visible112 alone not selected')
for updates,expected in [({'quota_chain':['800000 100000']},8),({'quota_chain':['max 100000','400000 100000']},4),({'available_CPU_budget':6},6),({'available_RAM':6*1024**3},3),({'available_disk':455*1024**3+12*1024**3},2)]:
 assert m.admitted_width(**dict(args,**updates))['width']==expected;checks.append('independent bottleneck caps '+str(expected))
for updates in [{'quota_visibility_complete':False},{'quota_chain':[]},{'quota_chain':['0 100000']},{'available_CPU_budget':0},{'available_disk':0}]:
 try:m.admitted_width(**dict(args,**updates))
 except (AssertionError,ValueError):checks.append('unknown or invalid resource rejected '+str(updates))
 else:raise AssertionError('unproven capacity admitted')
rows=[dict(sequence_id=str(i)) for i in range(9)]
r=m.run_dynamic(rows,3,lambda row:dict(sequence_id=row['sequence_id'],exact_payload=17))
assert r['state']=='completed' and r['full_requested_batch_completed'] and len(r['results'])==9 and len(set(r['launched']))==9;checks.append('normal workload each sequence exactly once')
r=m.run_dynamic(rows,3,lambda row: (_ for _ in ()).throw(AssertionError('must not run')),lambda:True)
assert r['state']=='drained_partial_preserved' and not r['launched'] and len(r['unlaunched'])==9 and not r['full_requested_batch_completed'];checks.append('prelaunch drain runs nothing and never claims complete')
barrier=threading.Barrier(3);drain=threading.Event();finished=[];lock=threading.Lock()
def work(row):
 barrier.wait(timeout=5)
 if row['sequence_id']=='0':drain.set()
 else:time.sleep(.05)
 with lock:finished.append(row['sequence_id'])
 return dict(sequence_id=row['sequence_id'],exact_payload=17)
r=m.run_dynamic(rows,3,work,drain.is_set)
assert set(r['launched'])==set(finished)=={'0','1','2'} and len(r['results'])==3 and len(r['unlaunched'])==6
assert r['state']=='drained_partial_preserved' and not r['in_flight_terminated'] and not r['full_requested_batch_completed'];checks.append('mid-run drain preserves all3 in-flight results and launches no remainder')
barrier=threading.Barrier(3);finished=[]
def failure(row):
 barrier.wait(timeout=5)
 if row['sequence_id']=='0':raise RuntimeError('controlled first attempt failure')
 time.sleep(.05);finished.append(row['sequence_id']);return row
r=m.run_dynamic(rows,3,failure)
assert r['state']=='failed_preserved' and len(r['failures'])==1 and set(finished)=={'1','2'} and len(r['launched'])==3 and len(r['unlaunched'])==6 and not r['automatic_retry'];checks.append('failure stops further dispatch and preserves other in-flight completions')
def unreadable():raise OSError('controlled unreadable drain observation')
r=m.run_dynamic(rows,3,lambda row:row,unreadable)
assert r['state']=='drain_observation_failed_preserved' and not r['launched'] and r['drain_observation_errors'] and not r['full_requested_batch_completed'];checks.append('unreadable drain observation fails closed without dispatch')
barrier=threading.Barrier(3);observations=[0]
def control_read():
 observations[0]+=1
 if observations[0]>4:raise OSError('controlled control read failure after initial3')
 return False
def in_flight(row):barrier.wait(timeout=5);time.sleep(.02);return row
r=m.run_dynamic(rows,3,in_flight,control_read)
assert r['state']=='drain_observation_failed_preserved' and len(r['results'])==3 and len(r['unlaunched'])==6 and not r['in_flight_terminated'];checks.append('mid-run drain read failure still collects every in-flight result')
result=dict(at=datetime.datetime.now().astimezone().isoformat(),passed=len(checks),checks=checks,synthetic_only=True,resource_values_are_synthetic_not_current_admission=True,remote_calls=0,real_sequence_execution=False,numerical_oracles_changed=False,live_scheduler_changed=False,original_tolerances_unchanged=True,extra_parallelism_or_speedup_proven=False,source_sha256=hashlib.sha256((HERE/'scheduler.py').read_bytes()).hexdigest(),checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
with (HERE/'synthetic-controls-with-observation-failures.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result))
