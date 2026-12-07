"""Collect terminal A100 artifacts and independently rerun the original full46 join.
Read-only toward ClearML; output is an exclusive directory on local external disk.
"""
from pathlib import Path
import argparse,json,hashlib,subprocess,sys,tarfile,shutil
import requests
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
MANIFEST_SHA='28e28d2570d07f5fa2127120f82989870fe046f8d9c808ca645cf3338b918a04'
PACKAGE_SHA='b39feb297d004c178077d46e67f3d3622f9b418c4969c345de71f9caf24a28be'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--submission',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();assert not sys.flags.optimize
 submission=json.loads(args.submission.read_bytes());t=Task.get_task(task_id=submission['task_id']);t.reload()
 assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==submission['source_sha256']
 assert str(t.status) in ('completed','failed','stopped'),'Wait for terminal state'
 out=args.output.absolute();assert out.is_relative_to(Path('/Volumes/Data/test/recover-before-fuse'))
 assert not any(p.is_symlink() for p in (out,*out.parents));out.mkdir(exist_ok=False)
 registered={}
 for name,a in t.artifacts.items():
  assert Path(name).name==name and name not in ('','.','..') and a.url.startswith('http://10.100.34.118:8081/')
  dest=out/(name+'.artifact');h=hashlib.sha256();n=0
  with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(20,120)) as response:
   assert response.status_code==200;response.raw.decode_content=False
   with dest.open('xb') as f:
    for b in iter(lambda:response.raw.read(4*1024**2),b''):f.write(b);h.update(b);n+=len(b)
  assert n==a.size and h.hexdigest()==a.hash
  registered[name]={'path':str(dest),'bytes':n,'sha256':h.hexdigest()}
 receipt={'task':t.id,'status':str(t.status),'registered_artifacts':registered,'all_registered_SHA_readback':True,'full46_numerical_join_passed':False,'scientific_acceptance':False}
 (out/'transport-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 if str(t.status)!='completed':print(json.dumps({'status':str(t.status),'failure_artifacts_preserved':True}));return
 assert sha(P/'inputs.tar')==PACKAGE_SHA
 stage=out/'driver';stage.mkdir()
 with tarfile.open(P/'inputs.tar') as archive:
  for member in archive:
   assert member.isfile() and Path(member.name).name==member.name and member.name not in ('.','..')
   if member.name.endswith('.py') or member.name=='input-manifest.json':
    with (stage/member.name).open('xb') as f:shutil.copyfileobj(archive.extractfile(member),f)
 manifest=stage/'input-manifest.json';assert sha(manifest)==MANIFEST_SHA;data=json.loads(manifest.read_bytes());expected={r['sequence_id'] for r in data['rows']};assert len(expected)==46
 actual={name.removeprefix('independent-targets-') for name in registered if name.startswith('independent-targets-')};assert actual==expected
 report_root=out/'reports';report_root.mkdir();records=[]
 for sid in sorted(expected):
  execution=json.loads(Path(registered['execution-'+sid]['path']).read_bytes());assert execution['sequence']==sid and execution['failure'] is None
  folder=report_root/sid;folder.mkdir();report=folder/'independent-targets.json';shutil.copyfile(registered['independent-targets-'+sid]['path'],report);assert sha(report)==registered['independent-targets-'+sid]['sha256'];records.append({'sequence_id':sid,'path':sid+'/independent-targets.json','sha256':sha(report)})
 index=out/'local-report-index.json';index.write_text(json.dumps({'reports':records},indent=2)+'\n');joined=out/'local-full46-numeric-join.json'
 subprocess.run([sys.executable,str(stage/'join_mixed_teacher_numeric.py'),'--manifest',str(manifest),'--manifest-sha256',MANIFEST_SHA,'--report-index',str(index),'--report-index-sha256',sha(index),'--report-root',str(report_root),'--output',str(joined)],check=True)
 local=json.loads(joined.read_bytes());remote=json.loads(Path(registered['full46-numeric-join']['path']).read_bytes())
 for k,v in local.items():
  if k not in ('at','reports','report_index_sha256'):assert remote[k]==v,(k,'remote/local join differs')
 receipt.update(full46_numerical_join_passed=True,events=local['events'],factor_rows=local['factor_rows'],local_join_sha256=sha(joined),scientific_acceptance=False,priority_training_admitted=False)
 (out/'collection-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({k:receipt[k] for k in ('task','full46_numerical_join_passed','events','factor_rows','scientific_acceptance')}))
if __name__=='__main__':main()
