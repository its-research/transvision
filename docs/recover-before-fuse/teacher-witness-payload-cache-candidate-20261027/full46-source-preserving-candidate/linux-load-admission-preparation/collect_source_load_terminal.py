"""Read-only terminal collector for the separately authorized Linux source-load job."""
from pathlib import Path
import argparse,datetime,hashlib,json
P=Path(__file__).resolve().parent
HOST='http://10.100.34.118:8081'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--task-id',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not __import__('sys').flags.optimize
 preparation=json.loads((P/'preparation.json').read_bytes());expected=preparation['bootstrap_sha256'];assert sha(P/'bootstrap_linux_load_only.py')==expected
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 task=Task.get_task(task_id=a.task_id);task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==expected
 status=str(task.status);assert status in ('completed','failed','stopped','closed')
 out=a.output.absolute();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')) and not any(p.is_symlink() for p in [out,*out.parents]);out.mkdir(exist_ok=False)
 s=Session();downloads={}
 for name,artifact in task.artifacts.items():
  assert Path(name).name==name and name not in ('','.','..') and artifact.url.startswith(HOST+'/')
  path=out/(name+'.artifact');n=0;h=hashlib.sha256()
  with requests.get(artifact.url,headers=s.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as r:
   assert r.status_code==200;r.raw.decode_content=False
   with path.open('xb') as f:
    for b in iter(lambda:r.raw.read(1024**2),b''):
     n+=len(b);assert n<=artifact.size;h.update(b);f.write(b)
  assert n==artifact.size and h.hexdigest()==artifact.hash and sha(path)==artifact.hash
  downloads[name]={'path':str(path),'bytes':n,'sha256':h.hexdigest()}
 result={'at':datetime.datetime.now().astimezone().isoformat(),'task_id':task.id,'status':status,'bootstrap_sha256':expected,'artifacts':downloads,'all_registered_artifacts_full_SHA_readback':True,'Linux_source_load_qualified':False,'full46_numeric_accepted':False,'deployment_ready':False,'teacher_modified':False,'new_numeric_execution':False,'automatic_retry':False}
 if status=='completed':
  assert {'source-load-admission','import-log-0','import-log-1'}<=set(downloads)
  admission=json.loads(Path(downloads['source-load-admission']['path']).read_bytes())
  manifest=json.loads((P.parent/'explicit-verification-chain-v1/candidate-input-manifest.json').read_bytes());chain=manifest['verification_source_chain']
  assert admission['kind']=='Linux_full46_candidate_source_load_only' and admission['Linux_source_load_passed'] is True
  assert admission['overlay_sha256']==preparation['overlay_sha256'] and admission['original_runtime_SHA256']=='c2f672f4ffcbf1ea5705a1049695e50162e0e4501e3d7dc4f7db415d8e08e619'
  assert admission['candidate_input_manifest_SHA256']==sha(P.parent/'explicit-verification-chain-v1/candidate-input-manifest.json')
  assert admission['numpy']=='1.26.4' and admission['CUDA_disabled'] is True and admission['physical_nonoverlap_checked'] is True
  assert admission['full46_numeric_accepted'] is False and admission['deployment_ready'] is False and admission['teacher_modified'] is False and admission['automatic_retry'] is False
  assert admission['worker'] in ('10.100.34.27-3090:gpu0,1,2,3','10.100.34.27-3090:gpu4,5,6,7')
  # Check UUIDs from the bootstrap's literal set after matching its complete source SHA.
  import ast
  tree=ast.parse((P/'bootstrap_linux_load_only.py').read_bytes());gpu_map=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='UUIDS' for t in n.targets)))
  assert set(admission['physical_GPU_UUIDs'])==gpu_map[admission['worker']]
  producers=admission['producers'];expectations=manifest['source_expectation_sha256_by_producer'];assert len(producers)==2 and {r['producer'] for r in producers}==set(expectations)
  for i,row in enumerate(producers):
   log=Path(downloads['import-log-'+str(i)]['path']).read_text();lines=[l for l in log.splitlines() if l.startswith('{')];assert lines
   observed=json.loads(lines[-1]);assert observed=={k:v for k,v in row.items() if k!='producer'}
   assert row['source_expectation_SHA256']==expectations[row['producer']]
   assert row['actual_entry_SHA256']==chain['candidate_entry_sha256'] and row['actual_reader_SHA256']==chain['candidate_reader_sha256']
   assert row['target_trajectory_factor_modules_loaded'] is True and row['numerical_function_called'] is False and row['database_opened'] is False
  result.update(Linux_source_load_qualified=True,worker=admission['worker'],producer_imports=producers,remaining=['Explicit full46 execution or task-switch authorization and fresh whole-run admission','All46 actual independent target trajectory factor reports and strict full join'])
 for d in downloads.values():assert sha(d['path'])==d['sha256']
 with (out/'terminal-source-load-readback.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({'status':status,'artifacts_read_back':len(downloads),'Linux_source_load_qualified':result['Linux_source_load_qualified'],'full46_numeric_accepted':False}))
if __name__=='__main__':main()
