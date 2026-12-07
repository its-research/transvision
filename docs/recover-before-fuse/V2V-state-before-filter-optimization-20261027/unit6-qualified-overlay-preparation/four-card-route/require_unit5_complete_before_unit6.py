"""No writes or tasks: require the real unit5 full numerical and transport exit proof."""
from pathlib import Path
import hashlib,json
BASE=Path('/Volumes/Data/test/recover-before-fuse')
PREVIOUS=BASE/'V2V-unit5-four-card-complete-pipeline-20261028T0022'
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024**2),b''):h.update(block)
 return h.hexdigest()
def require_predecessor():
 required=['pipeline-terminal.json','authorized-unit5-complete.json','six-independent-checks-observed-exit.json','terminal-full-SHA-readback-observed-exit.json','direct-pipeline-tool-exit0.json']
 missing=[str(PREVIOUS/n) for n in required if not (PREVIOUS/n).is_file()]
 assert not missing,'unit5 predecessor evidence missing: '+repr(missing)
 load=lambda n:json.loads((PREVIOUS/n).read_bytes())
 assert load('pipeline-terminal.json')['failure'] is None
 for n in ['six-independent-checks-observed-exit.json','terminal-full-SHA-readback-observed-exit.json','direct-pipeline-tool-exit0.json']:assert load(n)['observed_exit_code']==0,n
 done=load('authorized-unit5-complete.json');assert done['task_id']=='d730774aadd849879a2f3e8244f87f2b'
 proof=Path(done['final_receipt']);assert proof.is_relative_to(PREVIOUS) and digest(proof)==done['sha256']
 r=json.loads(proof.read_bytes());assert r['unit_index']==5 and r['events']==310 and r['factor_rows']==39484
 assert r['complete_unit5_six_independent_checks_passed'] and r['observed_supervisor_exit_code']==0 and r['exact_full81_per_case_assertions_passed']
 assert r['semantic_ATOL_RTOL']==[1e-8,1e-8] and r['factor_ATOL_RTOL']==[1e-4,1e-4]
 for pin in r['complete_SHA_readback']:
  f=Path(pin['path']);assert f.stat().st_size==pin['bytes'] and digest(f)==pin['sha256'],str(f)
 assert digest(Path(r['database']['path']))==r['database']['sha256']
 return {'path':str(proof),'sha256':digest(proof),'task_id':done['task_id'],'all_six_and_files_rechecked':True}
if __name__=='__main__':
 try:print(json.dumps({'ready':True,'predecessor':require_predecessor()}))
 except AssertionError as e:print(json.dumps({'ready':False,'reason':str(e),'task_submitted':False}))
