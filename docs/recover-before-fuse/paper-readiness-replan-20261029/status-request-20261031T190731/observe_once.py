from pathlib import Path
import ast,datetime as dt,json,subprocess,shlex,time,concurrent.futures
import psutil
O=Path(__file__).resolve().parent
P=O.parent
TZ=dt.timezone(dt.timedelta(hours=8))
def now():return dt.datetime.now(TZ).isoformat()
def save(name,value):
 with (O/name).open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,default=str);f.write('\n')
 return value

def remote():
 src=P/'teacher1337-unused-runner-storage-byte-binding-fix-20261030/sequence0080/observe_current_CPU_and_production_readonly.py'
 tree=ast.parse(src.read_text());s=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='REMOTE' for t in n.targets))
 s=s.replace('ac39da6cd35858f158341df16995bfd9d9815f576cf3dd7ef34eba82da9295ee','961b003474345964da4538b66b2451ace9db4e32b5edbc3fa240c6637507bb83').replace('379486','444214')
 r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -c '+shlex.quote(s)],capture_output=True,text=True,timeout=45)
 return save('112-0016.json',dict(at=now(),returncode=r.returncode,stderr=r.stderr,observation=json.loads(r.stdout) if r.returncode==0 else r.stdout))

def local():
 root=P/'teacher1337-local-rank1-six-lossless-storage-preparation-20261031/sequence0001/attempt-once'
 expected={17833:1793439564.607865,18584:1793439720.248773}
 def sample():
  rows=[]
  for pid,created in expected.items():
   try:
    p=psutil.Process(pid);ct=p.create_time();assert abs(ct-created)<.02
    cpu=p.cpu_times();rows.append(dict(PID=pid,created=ct,status=p.status(),CPU_seconds=cpu.user+cpu.system))
   except psutil.NoSuchProcess:rows.append(dict(PID=pid,missing=True))
  return rows
 a=sample();s=time.monotonic();time.sleep(5);b=sample();wall=time.monotonic()-s
 files=[]
 for f in root.iterdir():
  if not f.is_file():continue
  z=dict(name=f.name,bytes=f.stat().st_size,mtime=dt.datetime.fromtimestamp(f.stat().st_mtime,TZ).isoformat())
  if f.suffix=='.log':
   with f.open('rb') as h:h.seek(max(0,f.stat().st_size-4500));z['tail']=h.read().decode(errors='replace')
  if f.name in ['actual-exit.json','complete-storage-readback.json']:z['value']=json.loads(f.read_text())
  files.append(z)
 return save('mac-0001.json',dict(at=now(),started=json.loads((root/'actual-start.json').read_text())['at'],before=a,after=b,sample_wall_seconds=wall,files=files,read_only=True))

def platform():
 from clearml import Task
 from clearml.backend_api.session import Session
 resp=Session().send_request('workers','get_all',json={});resp.raise_for_status();body=resp.json();assert body['meta']['result_code']==200
 ws=[{k:w.get(k) for k in ['id','task','last_activity_time','queues']} for w in body['data'].get('workers',[]) if any(t in w.get('id','') for t in ['A100','3090','5090','ubuntu26-2'])]
 ids={'A100_whole':'f445ea5c48594506ad227cc34ed8e37d','A100_rear':'92a82e0782c1499987fb9e9fcbbea248','V2V_unit5':'d730774aadd849879a2f3e8244f87f2b','SparseCoop':'bee9ce794b6a409da94e810ea7c5529c'}
 tasks={}
 for name,tid in ids.items():
  t=Task.get_task(task_id=tid);t.reload();d=t.data.to_dict();tasks[name]={k:d.get(k) for k in ['id','status','started','completed','last_update','last_worker']};tasks[name]['artifact_count']=len(t.artifacts)
 return save('platform.json',dict(at=now(),workers=ws,tasks=tasks,read_only=True))

def teacher():
 f=P/'teacher3407-3090-optimized-restart-20261029/dispatch/observe_optimized_attempt.py'
 r=subprocess.run(['/Users/lbin/.local/share/clearml/venv/bin/python','-B',str(f)],capture_output=True,text=True,timeout=80)
 return save('teacher-observer.json',dict(at=now(),returncode=r.returncode,stderr=r.stderr,observation=json.loads(r.stdout) if r.returncode==0 else r.stdout))

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 futures={pool.submit(f):name for name,f in [('112',remote),('mac',local),('platform',platform),('teacher',teacher)]}
 for f in concurrent.futures.as_completed(futures):
  name=futures[f]
  try:r=f.result();print(json.dumps(dict(check=name,passed=True,at=r['at'])),flush=True)
  except Exception as e:save(name+'-error.json',dict(at=now(),error=repr(e)));print(json.dumps(dict(check=name,passed=False,error=repr(e))),flush=True)
