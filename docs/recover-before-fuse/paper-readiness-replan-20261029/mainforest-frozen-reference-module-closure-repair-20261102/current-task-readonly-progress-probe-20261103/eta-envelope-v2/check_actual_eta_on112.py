"""Use original ETA producer classes with synthetic clocks; never a live probe."""
from pathlib import Path
import importlib.util,json,tempfile,hashlib

p=Path(__file__).parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
m=load('probe_software_only',p/'probe.py')
eta=load('original_stage_eta',p/'storage_stage_eta_candidate.py')
durable=load('original_durable_eta',p/'durable_eta_log_candidate.py')
root=Path(tempfile.mkdtemp(prefix='rbf-owned-real-eta-shape-'))
(root/'request.json').write_text(json.dumps({'attempt_id':m.TARGET}))
rank=root/'attempt/ranks/rank2';rank.mkdir(parents=True)
clock=[0.0]
stage=eta.StageETA('fresh_state',total=99,unit='states',clock=lambda:clock[0],wall_clock=lambda:clock[0])
writer=durable.DurableETALog(rank/'eta.jsonl',attempt_id=m.TARGET+'-rank2',max_bytes=65536)
checks=[]
for tick,count in [(1,0),(2,17),(3,17)]:
    clock[0]=tick;writer.emit(stage.report(count))
writer.close()
original,head=durable.read_verified(rank/'eta.jsonl',attempt_id=m.TARGET+'-rank2',max_bytes=65536)
snapshot=m.snapshot(root);row=snapshot['files'][0]
observed=[v['record'] for v in row['tail_records']]
assert observed==original
checks.append('all actual StageETA fields survive original DurableETALog envelope')
assert [v['completed'] for v in observed]==[0,17,17]
checks.append('heartbeat leaves completed unchanged')
assert observed[-1]['seconds_since_actual_progress']==1
checks.append('age of last actual progress retained')
assert observed[-1]['unit']=='states' and observed[-1]['total']==99
checks.append('unit and stage total retained')
assert row['diagnostic_tail_only'] is True and row['full_ETA_hash_chain_verified'] is False
checks.append('tail observation explicitly not full chain acceptance')
assert m.selected({'record':{'model_payload':'excluded','completed':17}})=={'record':{'completed':17}}
checks.append('nested non-whitelist payload excluded')
proof={'checks':checks,'count':len(checks),'original_producer_sources':{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ['storage_stage_eta_candidate.py','durable_eta_log_candidate.py']},'probe_SHA256':hashlib.sha256((p/'probe.py').read_bytes()).hexdigest(),'actual_probe_or_Task_or_database_or_model_executed':False,'synthetic_original_producer_classes_only':True}
(p/'actual-ETA-controls.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
