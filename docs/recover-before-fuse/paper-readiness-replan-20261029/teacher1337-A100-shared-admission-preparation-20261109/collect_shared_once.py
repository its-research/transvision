"""Full registered SHA readback of one shared-source admission task on112."""
from pathlib import Path
import datetime,hashlib,json,os,sys
from urllib.parse import urlsplit
R=Path(__file__).resolve().parent
SHA="e6c522d222551e2424dfaa56b700046f6a38a3a059e57b44cc1a33b823121bd5"
def validate(report,task,worker):
 assert report['task']==task and report['worker']==worker and report['entry_SHA256']==SHA
 assert report['status']=='source_admission_completed'
 assert report['scientific_execution'] is False and report['full_teacher_admission'] is False and report['full_output_capacity_admitted'] is False
 b=report['source_binding'];assert b['source_files_full_SHA']==51 and b['original_input_files_full_SHA']==32692 and b['whole_schedule_sequences']==46 and b['whole_schedule_events']==7445 and b['factor_reference_rows']==229212
 assert b['original_constructor_binding_exact'] is True and b['numeric_oracle_called'] is False and b['model_forward_executed'] is False and b['torch_imported'] is False
 assert report['supplement_readback']['files']==78 and report['cache_readback']['files']==32677
 assert report['resources']['new_resource_caps'] is False and report['resources']['GPU_disabled'] is False
 return True
def main():
 assert sys.platform=='linux' and not sys.flags.optimize
 os.environ['CLEARML_API_HOST']='http://10.100.35.118:8008';os.environ['CLEARML_FILES_HOST']='http://10.100.34.118:8081'
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 a=json.loads((R/'attempt.json').read_bytes());t=Task.get_task(task_id=a['task_id']);t.reload()
 if str(t.status) not in ('completed','failed','stopped'):print(json.dumps({'same_Task':t.id,'status':str(t.status),'waiting':True}));return
 assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==SHA
 assert t.data.last_worker in ('10.100.34.18-A100:gpu0,1,2,3','10.100.34.18-A100:gpu4,5,6,7')
 out=R/'terminal-readback-once';out.mkdir(exist_ok=False)
 platform={'task':t.id,'status':str(t.status),'worker':t.data.last_worker,'started':str(t.data.started),'completed':str(t.data.completed),'artifacts':list(t.artifacts)}
 (out/'platform.json').write_text(json.dumps(platform,indent=2)+'\n');pins=[]
 for name,a in t.artifacts.items():
  assert name in ('source-admission.json','source-source-binding.json','source-child.stdout.log','source-child.stderr.log')
  assert 0<=a.size<16*1024**2;u=urlsplit(a.url);assert u.scheme=='http' and u.netloc=='10.100.34.118:8081'
  h=hashlib.sha256();n=0
  with requests.get(a.url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,60)) as response:
   assert response.status_code==200 and response.headers.get('Content-Encoding','identity')=='identity';response.raw.decode_content=False
   with (out/name).open('xb') as f:
    for b in iter(lambda:response.raw.read(1024**2),b''):n+=len(b);assert n<=a.size;h.update(b);f.write(b)
  assert n==a.size and h.hexdigest()==a.hash and hashlib.sha256((out/name).read_bytes()).hexdigest()==a.hash
  pins.append({'name':name,'bytes':n,'SHA256':a.hash,'full_readback':True})
 passed=False
 if str(t.status)=='completed':
  assert set(t.artifacts)=={'source-admission.json','source-source-binding.json','source-child.stdout.log','source-child.stderr.log'}
  report=json.loads((out/'source-admission.json').read_bytes());validate(report,t.id,t.data.last_worker)
  assert json.loads((out/'source-source-binding.json').read_bytes())==report['source_binding'];passed=True
 proof={'at':datetime.datetime.now().astimezone().isoformat(),'platform':platform,'artifacts':pins,'shared_source_admission_passed':passed,'scientific_execution':False,'full_teacher_accepted':False,'Mac_computation':False,'automatic_retry':False}
 (out/'complete-readback.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
if __name__=='__main__':main()
