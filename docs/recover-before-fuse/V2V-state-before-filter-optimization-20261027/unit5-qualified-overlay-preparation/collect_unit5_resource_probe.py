import pathlib,json,hashlib,contextlib,io,datetime
P=pathlib.Path(__file__).resolve().parent
SUPPORT=pathlib.Path('/Volumes/Data/test/recover-before-fuse/V2V-independent-raw-context-inputs-20261023/ubuntu26-full-replay-20261025/remaining80-first-wave-20261026')
submission=json.loads((P/'unit5-resource-probe-submission.json').read_text())
TASK=submission['task_id']
assert submission['source_sha256']==hashlib.sha256((SUPPORT/'resource-probe.py').read_bytes()).hexdigest()
def main():
 from clearml import Task
 from clearml.backend_api.session import Session
 import requests
 t=Task.get_task(task_id=TASK);t.reload()
 assert hashlib.sha256(t.data.script.diff.encode()).hexdigest()==submission['source_sha256']
 if str(t.status)!='completed':return {'task':TASK,'status':str(t.status),'collected':False,'automatic_retry':False}
 a=t.artifacts['resource-readonly'];url=a.url.replace('10.100.35.118:8081','10.100.34.118:8081')
 with requests.get(url,headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),stream=True,allow_redirects=False,timeout=(15,60)) as response:
  response.raise_for_status();response.raw.decode_content=False;raw=response.raw.read()
 assert len(raw)==a.size and hashlib.sha256(raw).hexdigest()==a.hash
 f=P/'unit5-resource-probe-readback.json'
 if f.exists():assert f.read_bytes()==raw
 else:f.write_bytes(raw)
 r=json.loads(raw);plan=json.loads((SUPPORT.parent/'nominal-path-fix/execution-plan.json').read_text())
 assert r['worker']=='ubuntu26-2:gpu0,1,2,3,4,5,6,7'
 assert r['gpu']['returncode']==r['compute_processes']['returncode']==0
 lines=[x.split(',') for x in r['gpu']['stdout'].splitlines() if x.strip()]
 uuids={x[0].strip().removeprefix('GPU-').lower() for x in lines}
 assert len(lines)==len(uuids)==8 and uuids==set(plan['allowed_host_gpu_uuids'])
 assert all('2080 Ti' in x[1] for x in lines)
 assert not r['compute_processes']['stdout'].strip()
 assert r['memory']['MemAvailable']>8*1024**3
 assert r['disk']['free']>454501766510+2*1024**3
 out={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'task':TASK,'status':str(t.status),'registered_size':a.size,'registered_sha256':a.hash,'full_readback_verified':True,'physical_GPU_set_verified':True,'no_compute_processes_at_sample':True,'single_unit_inherited_resource_floor_passed':True,'four_parallel_lane_capacity_admitted':False,'resources':r,'sample_not_permanent_reservation':True,'teacher_modified':False}
 (P/'unit5-resource-probe-collection-receipt.json').write_text(json.dumps(out,indent=2));return out
if __name__=='__main__':
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):result=main()
 print(json.dumps(result))
