import pathlib,os,json,time,datetime,hashlib,subprocess
expected='4d042ba32b19083403036321ab1a3d39bba7a242b71a1db24832b28e7de23807'
root=pathlib.Path('/home/lbin/rbf-teacher1337-remaining23-rank7-source-once-20261028')
out={'observed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'remote_epoch_seconds':time.time(),'hostname':os.uname().nodename,'target_remote_code_sha256':expected,'target_root':str(root),'matched_processes':[],'read_errors':{},'root_exists':root.exists(),'read_only':True}
boot=float(next(x.split()[1] for x in pathlib.Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
hz=os.sysconf('SC_CLK_TCK')
for p in pathlib.Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:args=(p/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,ProcessLookupError):continue
 except OSError as e:
  out['read_errors'][type(e).__name__]=out['read_errors'].get(type(e).__name__,0)+1;continue
 if len(args)<3 or args[1]!=b'-c' or hashlib.sha256(args[2]).hexdigest()!=expected:continue
 try:
  stat=(p/'stat').read_text();tail=stat[stat.rfind(')')+2:].split()
  start=boot+int(tail[19])/hz
  item={'pid':int(p.name),'ppid':int(tail[1]),'state':tail[0],'process_start_utc':datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),'CPU_seconds':(int(tail[11])+int(tail[12]))/hz,'cwd':os.readlink(str(p/'cwd')),'command_identity':'python3 -c exact approved REMOTE code SHA; arguments not emitted'}
  ps=subprocess.run(['ps','-p',p.name,'-o','pid=,ppid=,lstart=,etime=,time=,stat=,comm='],capture_output=True,text=True)
  item['ps_returncode']=ps.returncode;item['ps_stdout']=ps.stdout
  out['matched_processes'].append(item)
 except OSError as e:out['matched_processes'].append({'pid':int(p.name),'snapshot_error':type(e).__name__})
out['root_small_records']={}
for name in ('resource-admission.json','source-contract.json','source-terminal.json'):
 p=root/name;r={'exists':p.exists()}
 if p.exists():
  st=p.stat();r.update(bytes=st.st_size,mtime_utc=datetime.datetime.fromtimestamp(st.st_mtime,datetime.timezone.utc).isoformat())
  if st.st_size<=1024*1024:
   b=p.read_bytes();r['sha256']=hashlib.sha256(b).hexdigest()
   if name in ('resource-admission.json','source-terminal.json'):r['value']=json.loads(b)
   else:
    value=json.loads(b);r['rank']=value.get('rank');r['source_task']=value.get('source_task');r['artifact_key']=value.get('artifact_key')
 out['root_small_records'][name]=r
print(json.dumps(out,ensure_ascii=False))
