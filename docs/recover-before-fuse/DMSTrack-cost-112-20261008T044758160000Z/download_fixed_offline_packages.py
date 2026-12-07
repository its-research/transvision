import pathlib,subprocess,json,hashlib
s=pathlib.Path(__file__).parent;w=s/'pinned-offline-package-download';w.mkdir(exist_ok=False);lock=s/'environment-lock-v3.txt';assert hashlib.sha256(lock.read_bytes()).hexdigest()=='f50729a5e8996dd7eda4c1780005e945a0a3b481d255ac6a2367ea5267fe7eb8'
cmd=['/home/lbin/miniconda3/envs/py37/bin/python','-m','pip','download','--no-deps','--no-cache-dir','--retries','0','--timeout','60','--extra-index-url','https://download.pytorch.org/whl/cpu','-r',str(lock),'--dest',str(w)]
try:
 with (s/'offline-package-download.log').open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1800)
 r={p.name:{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in w.iterdir()}
 (s/'offline-package-download-completed.json').write_text(json.dumps({'files':r,'original_lock_SHA':'f50729a5e8996dd7eda4c1780005e945a0a3b481d255ac6a2367ea5267fe7eb8','installed':False,'science_started':False}))
except BaseException as e:
 (s/'offline-package-download-failure.json').write_text(json.dumps({'type':type(e).__name__,'error':str(e),'partial_downloads_preserved':True}));raise
