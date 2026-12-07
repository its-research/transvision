"""Collect the existing first probe once; no submission or task mutation."""
from pathlib import Path
import json,hashlib,datetime,urllib.parse
P=Path(__file__).resolve().parent
SETS={'ubuntu26-2:gpu0,1,2,3':{'cb25f779-7739-80fd-839f-518b96d9fdce','9223f2c3-17fd-8061-278c-abafe4c8a1de','1642eeac-6fb2-2254-4570-96e99452c91c','d19154bd-5c8e-8bbb-f9e3-4692c8fbe550'},'ubuntu26-2:gpu4,5,6,7':{'74c7ba00-1d65-9039-988c-45116d2bdf68','fe2b9c44-2d5b-7767-9f4a-fbcf430e20bb','af7d1583-f687-75c5-b5de-b63f1a114a75','aa47bd10-e273-6056-6ce0-b49771e204fc'}}
def main():
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 s=json.loads((P/'readonly-four-card-resource-probe-submission.json').read_text());t=Task.get_task(task_id=s['task_id']);t.reload()
 assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==s['source_sha256']==hashlib.sha256((P/'readonly_four_gpu_resources.py').read_bytes()).hexdigest()
 if str(t.status)!='completed':return {'task_id':t.id,'status':str(t.status),'collected':False,'no_retry':True}
 a=t.artifacts['resource-readonly'];url=a.url.replace('10.100.35.118:8081','10.100.34.118:8081');u=urllib.parse.urlsplit(url)
 assert u.scheme=='http' and u.netloc=='10.100.34.118:8081' and not u.username and not u.query
 with requests.get(url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,60)) as response:
  response.raise_for_status();response.raw.decode_content=False;raw=response.raw.read()
 assert len(raw)==a.size and hashlib.sha256(raw).hexdigest()==a.hash
 f=P/'readonly-four-card-resource-full-readback.json'
 if f.exists():assert f.read_bytes()==raw
 else:f.write_bytes(raw)
 r=json.loads(raw);assert r['worker'] in SETS
 assert r['gpu']['returncode']==r['compute_processes']['returncode']==0
 lines=[x.split(',') for x in r['gpu']['stdout'].splitlines() if x.strip()];ids={x[0].strip().removeprefix('GPU-').lower() for x in lines}
 assert len(lines)==4 and ids==SETS[r['worker']]
 assert all('2080 Ti' in x[1] for x in lines)
 occupied={x.split(',')[0].strip().removeprefix('GPU-').lower() for x in r['compute_processes']['stdout'].splitlines() if x.strip()}
 cg=r['effective_cgroup'];headroom=r['memory']['MemAvailable']
 if cg.get('memory.max') not in (None,'max'):
  headroom=min(headroom,int(cg['memory.max'])-int(cg['memory.current']))
 checks={'selected_GPU_compute_empty':not bool(occupied&ids),'host_and_effective_memory_floor':headroom>8*1024**3,'original_disk_floor':r['disk']['free']>454501766510+2*1024**3}
 out={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task_id':t.id,'status':str(t.status),'registered_bytes':a.size,'registered_sha256':a.hash,'full_SHA_readback_verified':True,'physical_GPU_set_verified':True,'checks':checks,'all_resource_floors_passed':all(checks.values()),'effective_memory_headroom_bytes':headroom,'resources':r,'production_started':False,'sample_not_reservation':True,'teacher_modified':False}
 (P/'readonly-four-card-resource-collection-observed.json').write_text(json.dumps(out,indent=2)+'\n')
 return out
if __name__=='__main__':print(json.dumps(main()))
