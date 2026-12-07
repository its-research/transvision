"""One read-only snapshot; writes local evidence only, never dispatches jobs."""
import concurrent.futures,datetime,hashlib,json,os,subprocess,time
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'heartbeat-20261029T0604'
TZ=datetime.timezone(datetime.timedelta(hours=8))
def stamp():return datetime.datetime.now(TZ).isoformat()
def save(name,data):
    (ROOT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str)+'\n')
def clearml_snapshot():
    from clearml import Task
    from clearml.backend_api.session import Session
    previous=json.loads((PREV/'ClearML-live.json').read_text())
    s=Session()
    def api(service,action,payload):
        response=s.send_request(service=service,action=action,json=payload)
        data=response.json()
        if data.get('meta',{}).get('result_code',200)!=200:raise RuntimeError(str(data.get('meta')))
        return data['data']
    def task_one(item):
        key,v=item;t=Task.get_task(task_id=v['task']);d=t.data
        return key,dict(task=t.id,status=str(t.status),started=str(d.started),completed=str(d.completed),last_update=str(d.last_update),last_worker=d.last_worker,artifacts=[{'name':n,'bytes':a.size,'sha256':a.hash} for n,a in t.artifacts.items()])
    result={'read_only':True,'checked_at':stamp(),'errors':{}}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(task_one,x):x[0] for x in previous['tasks'].items()}
        result['tasks']={}
        for f in concurrent.futures.as_completed(futures):
            try:k,v=f.result();result['tasks'][k]=v
            except Exception as e:result['errors'][futures[f]]=repr(e)
    try:result['workers']=api('workers','get_all',{'last_seen':120})['workers']
    except Exception as e:result['errors']['workers']=repr(e)
    try:
        now=time.time();ids=[w['id'] for w in result.get('workers',[]) if any(x in w['id'] for x in ['A100','3090','5090','ubuntu26-2'])]
        result['metrics']=api('workers','get_stats',{'from_date':now-360,'to_date':now,'interval':60,'worker_ids':ids,'items':[{'key':x,'category':'avg'} for x in ['gpu_usage','gpu_memory_used','memory_free','cpu_usage']],'split_by_variant':True})
    except Exception as e:result['errors']['metrics']=repr(e)
    try:
        events=api('events','get_task_log',{'task':'8c007e2ab4a84fc0985ddbf0cfedf94b','batch_size':1200,'order':'desc'}).get('events',[])
        records=[]
        for event in events:
            for line in event.get('msg','').splitlines():
                try:record=json.loads(line)
                except (ValueError,TypeError):continue
                if isinstance(record,dict) and 'phase' in record:records.append({'timestamp':event.get('timestamp'),'record':record})
        records.sort(key=lambda x:x['timestamp'] or 0)
        result['teacher_structured']=records;result['teacher_internal']={};running={}
        for x in records:
            r=x['record'];seq=r.get('sequence');phase=r['phase']
            if phase=='sequence_internal_progress':result['teacher_internal'][seq]=x
            if phase=='sequence_independent_running':running.setdefault(seq,[]).append(x)
        result['teacher_CPU']=[]
        for seq,rows in sorted(running.items()):
            a=rows[-1];p=rows[-2] if len(rows)>1 else None
            result['teacher_CPU'].append({'sequence':seq,'latest':a['record'],'timestamp':a['timestamp'],'wall_delta_seconds':a['record']['wall_seconds']-p['record']['wall_seconds'] if p else None,'CPU_delta_seconds':a['record']['CPU_seconds']-p['record']['CPU_seconds'] if p else None})
        result['teacher_terminal_records']=[x for x in records if any(t in x['record']['phase'] for t in ['completed','finished','failed','error'])]
        result['returned_event_count']=len(events)
    except Exception as e:result['errors']['logs']=repr(e)
    result['checked_at']=stamp();save('ClearML-live.json',result)
    return {'source':'ClearML','errors':result['errors'],'statuses':{k:v['status'] for k,v in result['tasks'].items()},'internal':result.get('teacher_internal'),'CPU':result.get('teacher_CPU'),'terminal':result.get('teacher_terminal_records')}
def ssh_local_snapshot():
    remote='''import datetime,json,subprocess,shutil
from pathlib import Path
def cmd(a):return subprocess.run(a,text=True,capture_output=True,timeout=15)
mem={}
for line in Path('/proc/meminfo').read_text().splitlines():
 k,v=line.split(':',1)
 if k in ['MemAvailable','SwapFree']:mem[k]=int(v.split()[0])*1024
p=cmd(['docker','ps','--format','{{.Names}}']);ps_code=p.returncode;ps_error=p.stderr;names=p.stdout.splitlines();active=[]
for n in names:
 if any(k in n.lower() for k in ['rbf','teacher','forest']):
  st=cmd(['docker','inspect','--format','{{json .State}}',n]);log=cmd(['docker','logs','--tail','6',n]);active.append({'name':n,'state':json.loads(st.stdout) if st.returncode==0 else st.stderr,'tail':(log.stdout+log.stderr)[-3000:]})
p=cmd(['docker','inspect','--format','{{json .State}}','rbf-original1337-first0037-cache-numeric-20261028-numeric'])
print(json.dumps(dict(at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),**mem,disk=shutil.disk_usage('/home/lbin')._asdict(),active_container_names=names,active_RBF=active,container_query_returncode=ps_code,container_query_error=ps_error,**{'0037_state':json.loads(p.stdout) if p.returncode==0 else p.stderr})))
'''
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3','-'],input=remote,text=True,capture_output=True,timeout=60)
    result={'at':stamp(),'SSH_exit_code':p.returncode,'stderr':p.stderr,'data':json.loads(p.stdout) if p.returncode==0 else None,'Mac_external_disk':shutil.disk_usage('/Volumes/Data/test/recover-before-fuse')._asdict()}
    ps=subprocess.run(['ps','-axo','pid=,lstart=,etime=,time=,command='],text=True,capture_output=True,check=True).stdout
    processes=[]
    for line in ps.splitlines():
        if 'readback_original_rank' in line and 'python' in line:
            parts=line.strip().split(None,8)
            processes.append(dict(pid=int(parts[0]),start_local=' '.join(parts[1:6]),elapsed=parts[6],CPU_time=parts[7],command=parts[8]))
    result['local_transfer_processes']=processes
    result['transfer_receipts']={}
    for rank in [0,1]:
        d=Path('/Volumes/Data/test/recover-before-fuse/teacher1337-original-rank-transport-20261027')/f'rank{rank}'
        result['transfer_receipts'][str(rank)]={n:json.loads((d/n).read_text()) for n in ['started.json','complete-readback.json','failure.json'] if (d/n).exists()}
    save('112-and-local-live.json',result)
    pins=json.loads((PREV/'current-source-pins.json').read_text())
    pins['at']=stamp()
    for pin in pins['source_pins']:
        expected=pin['sha256'];pin['sha256']=hashlib.sha256(Path(pin['path']).read_bytes()).hexdigest();pin['matched_record']=pin['sha256']==expected
    save('current-source-pins.json',pins)
    return {'source':'112 and local','at':result['at'],'SSH_exit_code':p.returncode,'data':result['data'],'transfers':processes,'source_pins_match':all(x['matched_record'] for x in pins['source_pins'])}
if __name__=='__main__':
    ledger=ROOT.parent/'full-A-K-post-optimized-audit-reconciliation-20261021.json'
    (ROOT/'ledger-before-check.json').write_bytes(ledger.read_bytes())
    objective=Path('/Users/lbin/.codex/attachments/fe7b3ffd-6692-4c11-8198-014dbd00c8f7/goal-objective.md')
    save('objective-source.json',{'path':str(objective),'sha256':hashlib.sha256(objective.read_bytes()).hexdigest()})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fs=[pool.submit(clearml_snapshot),pool.submit(ssh_local_snapshot)]
        for f in concurrent.futures.as_completed(fs):
            try:print(json.dumps(f.result(),ensure_ascii=False,default=str),flush=True)
            except Exception as e:print(json.dumps({'snapshot_error':repr(e)}),flush=True)
