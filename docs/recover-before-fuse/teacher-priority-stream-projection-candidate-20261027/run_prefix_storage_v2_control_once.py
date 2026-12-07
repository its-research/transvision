"""One preserved eight-event original/candidate projection comparison, no model or oracle replay."""
import datetime,hashlib,json,os,re,subprocess,sys,traceback
from pathlib import Path
P=Path(__file__).resolve().parent
R=Path('/Volumes/Data/test/recover-before-fuse/teacher-hotpath-candidate-v2-20261022/readback')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not sys.flags.optimize and sys.platform=='darwin'
 out=P/'prefix-storage-v2-control-once';assert not out.exists()
 manifest=R/'result-evidence-manifest.json';assert sha(manifest)=='4da48702aa12c27b58f3b619ce5e9a25bdeca17b987b78d9804a503f362c60e7'
 data=json.loads(manifest.read_bytes());rows={r['path']:r for r in data['files']}
 needed=['results/original/audit.jsonl','results/candidate/audit.jsonl','results/independent-targets.json','results/comparison.json']
 readback=[]
 for name in needed:
  row=rows[name];p=R/name;assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256'];readback.append({'path':str(p),**row})
 independent=json.loads((R/'results/independent-targets.json').read_bytes());assert independent['independent_target_recomputation_passed'] and independent['independent_trajectory_passed']
 numeric=independent['results']['candidate']['result']['numeric'];assert numeric['events']==8 and numeric['labels']==26049 and numeric['atol']==numeric['rtol']==1e-8
 pressure=subprocess.check_output(['/usr/bin/memory_pressure','-Q'],text=True);free=int(re.search(r'free percentage:\s*(\d+)%',pressure).group(1));assert free>=40
 entry=P/'project_original_groups_storage_v2_candidate.py';entry_sha=sha(entry)
 preparation=json.loads((P/'storage-v2-candidate-and-failure-readback.json').read_bytes())
 assert entry_sha==preparation['new_entry_sha256']
 software=json.loads((P/'storage-v2-software-checks.json').read_bytes())
 assert software['entry_sha256']==entry_sha and len(software['synthetic_checks'])==12
 out.mkdir();(out/'binding.json').write_text(json.dumps({'at':datetime.datetime.now().astimezone().isoformat(),'inputs':readback,'entry_sha256':entry_sha,'memory_free_percentage':free,'sequential_fresh_processes':True,'NumPy_threads':1,'no_model_no_oracle_no_GPU':True,'existing_processes_untouched':True},indent=2)+'\n')
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
 reports={}
 try:
  for side in ['original','candidate']:
   for mode in ['materialized','stream']:
    name=side+'-'+mode;path=R/('results/'+side+'/audit.jsonl');target=out/name
    with (out/(name+'.log')).open('x') as log:subprocess.run([sys.executable,str(entry),'--mode',mode,'--audit',str(path),'--audit-sha256',rows['results/'+side+'/audit.jsonl']['sha256'],'--output',str(target)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    report=json.loads((target/'result.json').read_bytes());assert report['events_in_scope']==8 and report['labels']==26049
    reports[name]=report;print(json.dumps({'completed':name,'wall_seconds':report['wall_seconds'],'peak_RSS_bytes':report['process_peak_RSS_bytes']}),flush=True)
  reference=reports['original-materialized']['files'];assert len(reference)==1
  def payload(rows):return [{k:v for k,v in r.items() if k!='path'} for r in rows]
  for name,report in reports.items():assert payload(report['files'])==payload(reference),name
  # Reopen every output shard and check every group's numerical arrays, lengths and order, not only aggregate digests.
  import numpy as np
  paths=[Path(reports[name]['files'][0]['path']) for name in reports];streams=[p.open('rb') for p in paths];count=labels=0
  try:
   for line in streams[0]:
    value=json.loads(line);x=np.asarray(value['features'],dtype=np.float64);y=np.asarray(value['targets'],dtype=np.float64)
    for stream in streams[1:]:
     other=stream.readline();assert other==line;v=json.loads(other);assert np.array_equal(x,np.asarray(v['features'],dtype=np.float64)) and np.array_equal(y,np.asarray(v['targets'],dtype=np.float64))
    count+=1;labels+=len(y)
   assert all(stream.read()==b'' for stream in streams[1:])
  finally:
   for stream in streams:stream.close()
  assert labels==26049 and count==reference[0]['groups'] and sha(entry)==entry_sha
  for row in readback:assert sha(row['path'])==row['sha256']
  files=[]
  for p in sorted(out.rglob('*')):
   if p.is_file():files.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
  result={'at':datetime.datetime.now().astimezone().isoformat(),'events':8,'groups':count,'labels':labels,'all_four_projection_outputs_byte_exact':True,'every_group_feature_and_target_array_exact':True,'original_group_order_preserved':True,'original_validation_AST_preserved':True,'runs':reports,'full_SHA_readback':files,'scope':'existing real prefix8 only; four sequential processes under concurrent host workload, not full46 export or formal cost','numeric_teacher_oracle_repeated':False,'training_started':False,'full46_teacher_accepted':False,'priority_training_admitted':False,'original_producer_and_active_processes_changed':False,'automatic_retry':False}
  (out/'comparison-readback.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({'prefix_projection_control_passed':True,'events':8,'groups':count,'labels':labels,'four_outputs_byte_exact':True}))
 except BaseException as error:
  (out/'failure.json').write_text(json.dumps({'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),'automatic_retry':False},indent=2)+'\n');raise
if __name__=='__main__':main()
