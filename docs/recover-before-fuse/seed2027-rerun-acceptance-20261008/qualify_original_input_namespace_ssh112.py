"""Read-only original input loader qualification on112; no output archive reads."""
import base64,hashlib,json,shlex,subprocess
from pathlib import Path
import qualify_rank_v2_linux_ssh112 as base
HERE=base.HERE
JOB=base.JOB.split("(out/'tmp').mkdir()",1)[0]+r'''
import gc,time
sys.path.insert(0,str(root))
from forest_rank_inputs_candidate import load_rank_inputs
from receive_input_bundle_candidate import readback
base=Path('/Volumes/Data/test/recover-before-fuse')
manifest=json.loads((root/'manifest.json').read_bytes())
byte_proof=readback(base,manifest,max_bytes=134217728)
job=json.loads((root/'dispatch-binding.json').read_bytes())['jobs'][0]
plan=job['plan']
assert hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()==job['recipe_sha256']
index=base/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json'
events_path=base/'artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json'
proofs=[];seen=set();event_total=0;row_total=0
for rank in range(8):
 checkpoint,expected,events,groups,proof=load_rank_inputs(plan,index,events_path,rank=rank,world=8)
 assert not seen.intersection(proof['selected_sequences']);seen.update(proof['selected_sequences'])
 proof['selected_events']=sum(len(groups[s]) for s in proof['selected_sequences'])
 event_total+=proof['selected_events'];row_total+=proof['retained_reference_rows']
 proofs.append(proof)
 print(json.dumps({'stage':'original_input_rank_admission','completed_ranks':rank+1,'total_ranks':8,'time':time.time(),'scientific_acceptance':False}),flush=True)
 del checkpoint,expected,events,groups;gc.collect()
assert len(seen)==46 and event_total==7445 and row_total==225177
result={'status':'completed','ranks':proofs,'sequences':46,'events':event_total,'reference_rows':row_total,'full_byte_proof':byte_proof,'source_pins':p['source_pins'],'memory_peak_bytes':int((cg/'memory.peak').read_text()),'CPU_affinity':[2],'RAM_bytes':2147483648,'swap_bytes':0,'CUDA_disabled':True,'network_disabled':True,'scientific_acceptance':False,'real_output_archives_read':0}
raw=json.dumps(result,indent=2,allow_nan=False).encode()
(out/'result.json').write_bytes(raw)
(out/'terminal.json').write_text(json.dumps({'status':'completed','result_sha256':hashlib.sha256(raw).hexdigest()}))
'''

def main():
 receipt=HERE/'original-input-namespace-linux-launch-20261019.json';assert not receipt.exists()
 harness=base.HARNESS.replace('src=/home/lbin/rbf-virtual-storage-pipeline-controls-20261015,dst=/code,readonly','src=/home/lbin/rbf-forest2027-original-inputs-20261019/output/bundle,dst=/Volumes/Data/test/recover-before-fuse,readonly')
 files={'job.py':JOB.encode(),'harness.py':harness.encode(),'manifest.json':(HERE/'original-input-bundle-manifest-20261019.json').read_bytes(),'dispatch-binding.json':(HERE/'dispatch-binding.json').read_bytes()}
 for n in ('forest_rank_inputs_candidate.py','receive_input_bundle_candidate.py'):files[n]=(HERE/n).read_bytes()
 for n in ('guard_first_container_supervisor_candidate.py','exact_container_wall_guard.py'):files[n]=(base.HELPERS/n).read_bytes()
 files['qualification-contract.json']=json.dumps({'resource_contract':{'CPU_affinity':[2],'RAM_bytes':2147483648,'swap_bytes':0,'wall_seconds':240},'scope':'read-only original input namespace and all rank assignments; no output archives'}).encode()
 pins={n:hashlib.sha256(b).hexdigest() for n,b in files.items()};files['source-pins.json']=json.dumps(pins).encode()
 for n,b in files.items():
  if n.endswith('.py'):compile(b,n,'exec')
 deploy=base.lifecycle.DEPLOY.replace("'real_inputs_mounted':False","'real_inputs_mounted':True")
 value={'root':'/home/lbin/rbf-forest2027-input-namespace-20261019','files':{n:{'data':base64.b64encode(b).decode(),'sha256':hashlib.sha256(b).hexdigest()} for n,b in files.items()}}
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','lbin@10.100.35.112','python3 -u -c '+shlex.quote(deploy)],input=json.dumps(value),capture_output=True,text=True,timeout=30)
 record={'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'source_pins':pins,'scientific_acceptance':False,'real_output_archives_read':0}
 with receipt.open('x') as f:json.dump(record,f,indent=2)
 print(json.dumps(record));raise SystemExit(r.returncode)
if __name__=='__main__':main()
