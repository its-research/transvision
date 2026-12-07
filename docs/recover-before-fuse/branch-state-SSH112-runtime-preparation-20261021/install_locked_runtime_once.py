"""Install the byte-verified lock into the dedicated venv only; never launch replay."""
import datetime,fcntl,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path('/home/lbin/rbf-branch-state-runtime-20261021')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def main():
 assert Path(sys.prefix).resolve()==(ROOT/'venv').resolve()
 assert sys.version_info[:2]==(3,12)
 receipt=ROOT/'offline-install-attempt.json'
 with (ROOT/'offline-install.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not receipt.exists(),'preserve previous installation attempt; no automatic retry'
  verified=json.loads((ROOT/'wheelhouse-byte-readback.json').read_text())
  assert verified['lock_sha256']==sha(ROOT/'requirements.lock')=='55003f23aa79243bd0f33145180f0899c30c2767861f1701bf5ce03286823f51'
  assert len(verified['packages'])==26
  for row in verified['packages']:
   p=ROOT/'wheels'/row['filename'];assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
  expected_lines=[row['name']+' @ '+(ROOT/'wheels'/row['filename']).as_uri()+' --hash=sha256:'+row['sha256'] for row in verified['packages']]
  assert (ROOT/'offline-requirements.lock').read_text().splitlines()==expected_lines
  env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'pip-25.3-py3-none-any.whl'),TMPDIR=str(ROOT/'tmp'),PYTHONDONTWRITEBYTECODE='1')
  command=[sys.executable,'-m','pip','install','--no-index','--no-deps','--no-cache-dir','--require-hashes','-r',str(ROOT/'offline-requirements.lock')]
  state={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'entry_sha256':sha(Path(__file__)),'command':command,'status':'install_requested','original_download_stopped':False,'GPU_experiment_started':False}
  def save():receipt.write_text(json.dumps(state,indent=2)+'\n')
  save()
  try:
   with (ROOT/'offline-install.log').open('x') as output:
    result=subprocess.run(command,env=env,stdout=output,stderr=subprocess.STDOUT,timeout=900)
   state['pip_exit_code']=result.returncode;assert result.returncode==0
   check=subprocess.run([sys.executable,'-m','pip','check'],env=env,capture_output=True,text=True,timeout=90)
   state['pip_check']={'exit_code':check.returncode,'stdout':check.stdout,'stderr':check.stderr};assert check.returncode==0
   child_env=env.copy();child_env.pop('PYTHONPATH',None)
   code='import json,sys,numpy,scipy,torch; assert str(torch.__version__)=="2.6.0+cu124" and torch.version.cuda=="12.4"; assert numpy.__version__=="1.26.4" and scipy.__version__=="1.14.1"; print(json.dumps(dict(executable=sys.executable,prefix=sys.prefix,torch=str(torch.__version__),CUDA=torch.version.cuda,numpy=numpy.__version__,scipy=scipy.__version__,CUDA_allocation_performed=False)))'
   check=subprocess.run([sys.executable,'-c',code],env=child_env,capture_output=True,text=True,timeout=120)
   assert check.returncode==0,check.stderr
   state['fresh_interpreter_imports']=json.loads(check.stdout);state['status']='installed_and_import_verified'
  except BaseException as e:
   state.update(status='failed',error_type=type(e).__name__,error=str(e),automatic_retry=False);raise
  finally:
   state['checked_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
  print(json.dumps(state),flush=True)
if __name__=='__main__':main()
