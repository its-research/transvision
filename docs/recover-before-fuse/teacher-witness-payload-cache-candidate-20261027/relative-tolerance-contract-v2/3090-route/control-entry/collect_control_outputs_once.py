"""Read registered control artifacts once; no numerical re-execution, no task changes."""
from pathlib import Path,PurePosixPath
import argparse,ast,datetime,hashlib,json,math,stat,tarfile,zipfile
P=Path(__file__).resolve().parent;C=P.parents[1];HOST='http://10.100.34.118:8081'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--task-id',required=True);ap.add_argument('--entry-sha256',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not __import__('sys').flags.optimize
 assert sha(P/'bootstrap_control.py')==a.entry_sha256
 out=a.output.absolute();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse')) and not any(x.is_symlink() for x in [out,*out.parents]);out.mkdir(exist_ok=False)
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 task=Task.get_task(task_id=a.task_id);task.reload();assert hashlib.sha256(task.data.script.diff.encode()).hexdigest()==a.entry_sha256
 status=str(task.status);assert status in ('completed','failed','stopped','closed')
 session=Session();downloads={}
 for name,artifact in task.artifacts.items():
  assert Path(name).name==name and artifact.url.startswith(HOST+'/');dest=out/(name+'.artifact');n=0;h=hashlib.sha256()
  with requests.get(artifact.url,headers=session.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   with dest.open('xb') as f:
    for b in iter(lambda:response.raw.read(1024**2),b''):n+=len(b);assert n<=artifact.size;h.update(b);f.write(b)
  assert n==artifact.size and h.hexdigest()==artifact.hash and sha(dest)==artifact.hash
  downloads[name]={'path':str(dest),'bytes':n,'sha256':h.hexdigest()}
 proof={'at':datetime.datetime.now().astimezone().isoformat(),'task_id':task.id,'status':status,'entry_sha256':a.entry_sha256,'artifacts':downloads,'all_registered_artifact_SHA_read_back':True,'numeric_execution':False,'task_modified':False,'full46_accepted':False}
 if status!='completed':
  proof.update(control_qualified=False,automatic_retry=False)
 else:
  assert {'resource-admission','terminal','paired-control-results'}<=set(downloads)
  admission=json.loads(Path(downloads['resource-admission']['path']).read_bytes());terminal=json.loads(Path(downloads['terminal']['path']).read_bytes())
  assert admission['purpose']=='teacher_witness_payload_cache_control' and admission['resource_admission_passed'] and admission['CUDA_disabled'] and admission['physical_GPU_nonoverlap_verified']
  assert admission['numpy']=='1.26.4' and admission['launch_entry_sha256']==a.entry_sha256
  assert terminal['control_passed'] and terminal['entry_sha256']==a.entry_sha256 and terminal['full46_accepted'] is False
  plan=json.loads((P/'launch-inputs.json').read_bytes());plan_sha=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert terminal['launch_inputs_sha256']==plan_sha
  package=C/'published-package-full-readback.tar.gz';assert sha(package)==plan['assets']['code']['sha256']
  with tarfile.open(package) as tar:
   raw=tar.extractfile('run_linux_prefix_cache_control_once.py').read();assert hashlib.sha256(raw).hexdigest()==plan['control_entry_sha256']
   manifest=json.loads(tar.extractfile('linux-control-manifest.json').read());historical=json.loads(tar.extractfile('control-inputs/original-prefix-targets.json').read())['results']['candidate']['result']
  tree=ast.parse(raw);main_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main');core=next(n for n in ast.walk(main_node) if isinstance(n,ast.FunctionDef) and n.name=='core');ns={'json':json,'math':math};exec(compile(ast.fix_missing_locations(ast.Module(body=[core],type_ignores=[])),'<frozen-control-core>','exec'),ns)
  with zipfile.ZipFile(downloads['paired-control-results']['path']) as z:
   names=z.namelist();assert len(names)==len(set(names))
   for name in names:
    n=PurePosixPath(name);assert not n.is_absolute() and '..' not in n.parts and not stat.S_ISLNK(z.getinfo(name).external_attr>>16)
   assert z.testzip() is None
   def read(suffix):
    matches=[name for name in names if name==suffix or name.endswith('/'+suffix)];assert len(matches)==1
    assert z.getinfo(matches[0]).file_size<=2*1024**2;return json.loads(z.read(matches[0]))
   paired=read('paired-comparison.json');reports={v:read(v+'/result.json') for v in ['original','cached']}
  assert paired['complete8_event26049_label_numeric_and_trajectory_pair_exact'] and paired['original_1e_minus8_oracle_tolerance_preserved'] and paired['full46_accepted'] is False
  assert paired['reports']==reports and ns['core'](reports['original']['result'])==ns['core'](reports['cached']['result'])
  for variant,report in reports.items():
   expected_entry=manifest['input_files']['source/verify_portable_sequence_targets_candidate.py' if variant=='original' else 'candidate-entry.py']['sha256']
   assert report['entry_sha256']==expected_entry and report['database_sha256']==manifest['database']['sha256'] and report['control_entry_sha256']==plan['control_entry_sha256']
   result=report['result'];assert result['events']==8 and result['numeric']['labels']==result['trajectory']['labels']==26049
   assert ns['core'](result,True)==ns['core'](historical,True)
   sources=dict(historical['oracle_sources'])
   if variant=='cached':sources['compact_teacher_live_reader.py']=manifest['candidate_reader_sha256']
   assert result['oracle_sources']==sources
  proof.update(control_qualified=True,complete8_event26049_label_original_cached_result_pair_exact=True,original_tolerance_preserved=True,original_live_teacher_modified=False,formal_same_resource_speedup=False,full46_source_chain_and_join_still_required=True)
 for row in downloads.values():assert sha(Path(row['path']))==row['sha256']
 with (out/'complete-control-readback.json').open('x') as f:f.write(json.dumps(proof,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'task_status':status,'artifacts_read_back':len(downloads),'control_qualified':proof['control_qualified'],'full46_accepted':False}))
if __name__=='__main__':main()
