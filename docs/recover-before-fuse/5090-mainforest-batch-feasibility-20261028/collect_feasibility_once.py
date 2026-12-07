from pathlib import Path
import datetime,hashlib,json
import requests
from clearml import Task
from clearml.backend_api.session import Session
P=Path(__file__).resolve().parent
rec=json.loads((P/'batch-feasibility-submission.json').read_text());t=Task.get_task(task_id=rec['task_id']);raw=t.data.to_dict();s=Session()
assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==rec['source_sha256']
r=s.send_request('events','get_task_log',json={'task':t.id,'batch_size':100,'order':'desc'});r.raise_for_status();events=r.json()['data'].get('events',[])
now=datetime.datetime.now().astimezone();snapshot={'at':now.isoformat(),'task':t.id,'status':str(t.status),'started':str(raw.get('started')),'completed':str(raw.get('completed')),'last_worker':raw.get('last_worker'),'artifacts':[{'name':k,'size':a.size,'sha256':a.hash} for k,a in t.artifacts.items()],'events':events}
(P/(now.strftime('%Y%m%dT%H%M%S')+'-feasibility-live.json')).write_text(json.dumps(snapshot,indent=2,default=str)+'\n')
brief={k:v for k,v in snapshot.items() if k!='events'}
brief['recent_lines']=[e.get('msg','')[-2500:] for e in sorted(events,key=lambda x:x.get('timestamp',0))[-4:]]
if 'batch-feasibility' in t.artifacts:
 a=t.artifacts['batch-feasibility'];assert a.url.startswith('http://10.100.34.118:8081/')
 response=requests.get(a.url,headers=s.add_auth_headers({'Accept-Encoding':'identity'}),stream=True,timeout=(20,120),allow_redirects=False);assert response.status_code==200;response.raw.decode_content=False;b=response.raw.read();assert len(b)==a.size and hashlib.sha256(b).hexdigest()==a.hash
 report=json.loads(b);assert report['task_id']==t.id and report['plan']==rec['plan'] and not report['full46_accepted']
 path=P/'batch-feasibility-readback.json'
 if path.exists():assert path.read_bytes()==b
 else:path.write_bytes(b)
 receipt={'at':now.isoformat(),'task':t.id,'status':str(t.status),'artifact':a.url,'bytes':len(b),'sha256':a.hash,'full_registered_SHA_readback':True,'report':str(path),'frozen_entry_SHA_match':True,'no_scientific_full46_acceptance':True}
 (P/'batch-feasibility-readback-proof.json').write_text(json.dumps(receipt,indent=2)+'\n');brief['report']=report
print(json.dumps(brief,ensure_ascii=False,indent=2,default=str))
