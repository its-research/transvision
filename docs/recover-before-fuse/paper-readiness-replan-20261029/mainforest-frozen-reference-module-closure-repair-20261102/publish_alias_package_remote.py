"""112 source SHA, one authorized HTTP upload and complete HTTP SHA readback."""
from pathlib import Path
import sys,json,hashlib,datetime,platform,re
HOST='http://10.100.34.118:8081'
SIZE=1791462
SHA='da312c03a7bab0619d15e2fbe504399cd17bdd2e9000ed134ff4f97b6d599b4f'
PACKAGE=Path('/home/lbin/rbf-mainforest-reference-alias-package-preparation-20261102/paired-runtime-job-reference-alias-repair.tar.gz')
ROOT=Path('/home/lbin/rbf-mainforest-reference-alias-publication-once-20261102')
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def authority(g,entry):
 assert g['approved'] is True and g['scope']=='mainforest2027_reference_alias_package_publication_once'
 assert g['entry_SHA256']==entry and g['bytes']==SIZE and g['sha256']==SHA and g['destination']==HOST
 assert type(g['maximum_attempts']) is int and g['maximum_attempts']==1 and g['automatic_retry'] is False
 assert g['Mac_computation_allowed'] is False and g['experiment_execution_allowed'] is False
 assert g['source_deletion_allowed'] is False
def object_path(task_id):
 assert re.fullmatch('[0-9a-f]{32}',task_id)
 return 'Recover-Before-Fuse-Alias-Publication/'+task_id+'/artifacts/paired-runtime-job/paired-runtime-job-reference-alias-repair.tar.gz'
def publish(path,task_id,headers,post,get):
 assert path.stat().st_size==SIZE and sha(path)==SHA
 before=path.stat();key=object_path(task_id);url=HOST+'/'+key
 # Same multipart field/filename convention as the installed ClearML HTTP driver.
 with path.open('rb') as f:
  r=post(HOST,headers=headers,files={key:(key,f,'application/gzip')},allow_redirects=False,timeout=(15,120))
 assert r.status_code==200,'upload HTTP status '+str(r.status_code)
 h=hashlib.sha256();n=0
 with get(url,headers=dict(headers,**{'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,120)) as r:
  assert r.status_code==200 and r.headers.get('Content-Encoding','identity')=='identity'
  r.raw.decode_content=False
  for b in iter(lambda:r.raw.read(4*1024**2),b''):n+=len(b);assert n<=SIZE;h.update(b)
 after=path.stat()
 assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
 assert n==SIZE and h.hexdigest()==SHA
 return dict(name='paired-runtime-job',url=url,bytes=n,sha256=h.hexdigest(),full_byte_SHA_readback_passed=True,Mac_computation=False)
def main():
 assert platform.system()=='Linux' and not sys.flags.optimize
 p=json.load(sys.stdin);entry=sha(Path(__file__));authority(p['authorization'],entry)
 assert PACKAGE.is_file() and PACKAGE.stat().st_size==SIZE and sha(PACKAGE)==SHA
 mode=sys.argv[1];assert mode in ('preflight','publish')
 if mode=='preflight':
  print(json.dumps(dict(entry_SHA256=entry,bytes=SIZE,sha256=SHA,source_SHA_verified=True,HTTP_uploads=0)));return
 task_id=p['task_id'];object_path(task_id);ROOT.mkdir(exist_ok=False)
 (ROOT/'start.json').write_text(json.dumps(dict(started=datetime.datetime.now().astimezone().isoformat(),task_id=task_id,entry_SHA256=entry,authorization=p['authorization'],automatic_retry=False),indent=2)+'\n')
 import requests
 try:
  result=publish(PACKAGE,task_id,p['headers'],requests.post,requests.get);result.update(task_id=task_id,finished=datetime.datetime.now().astimezone().isoformat(),entry_SHA256=entry)
  (ROOT/'full-SHA-readback.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
 except BaseException as exc:
  # Do not persist headers, credentials or an HTTP response body.
  (ROOT/'failure.json').write_text(json.dumps(dict(error_type=type(exc).__name__,automatic_retry=False,task_id=task_id))+'\n');raise
if __name__=='__main__':main()
