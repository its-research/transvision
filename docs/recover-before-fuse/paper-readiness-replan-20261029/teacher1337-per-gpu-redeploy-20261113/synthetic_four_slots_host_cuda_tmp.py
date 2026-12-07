"""ClearML-managed four single-GPU container admission using synthetic data."""
import concurrent.futures
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
from clearml import Task

IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
WORKER = '10.100.34.18-A100:gpu0,1,2,3'
HOST_CACHE = '/home/ai-admin/.clearml/cache'

class DockerConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect('/var/run/docker.sock')

def api(method, path, payload=None):
    connection = DockerConnection('localhost', timeout=180)
    try:
        connection.request(method, path, body=json.dumps(payload) if payload is not None else None,
                           headers={'Content-Type': 'application/json'})
        response = connection.getresponse()
        raw = response.read()
        assert 200 <= response.status < 300, (path, response.status, raw[:1500])
        return raw if '/logs?' in path else (json.loads(raw) if raw else None)
    finally:
        connection.close()

LAUNCH = """
import glob,os,stat,sys
paths=glob.glob('/dev/nvidia*')+['/dev/null']
devices=[p for p in paths if stat.S_ISCHR(os.stat(p).st_mode)]
assert devices
args=['/usr/bin/python3.12','-B','/input/restrict.py','--writable','/output','--writable','/dev/shm','--writable','/tmp']
for path in devices: args.extend(['--writable',path])
args.extend(['--','/usr/bin/python3.12','-B','/input/child.py'])
os.execv(args[0],args)
"""

CHILD = """
import hashlib,json,os,socket,subprocess
from pathlib import Path
assert os.geteuid()==65534
assert len(subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines())==1
for family in (socket.AF_INET,socket.AF_INET6):
    try: socket.socket(family,socket.SOCK_STREAM)
    except PermissionError: pass
    else: raise AssertionError('network socket permitted')
for path in ('/input/fixture','/input/new','/var/tmp/unapproved'):
    try: Path(path).write_bytes(b'changed')
    except OSError: pass
    else: raise AssertionError('protected write permitted')
import ctypes
ctypes.CDLL('libcuda.so.1')
print('CUDA library mappings',[line for line in Path('/proc/self/maps').read_text().splitlines() if 'libcuda.' in line],flush=True)
import torch
assert torch.cuda.device_count()==1
x=torch.arange(32,device='cuda',dtype=torch.float64)
assert x.sum().item()==496.0
result=dict(uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip(),
            fixture_SHA256=hashlib.sha256(Path('/input/fixture').read_bytes()).hexdigest(),
            synthetic_sum=496,readonly_passed=True,socket_denial_passed=True)
Path('/output/result.json').write_text(json.dumps(result))
print(json.dumps(result),flush=True)
"""

def main():
    task = Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                     task_name='teacher1337 four single GPU slots synthetic admission',
                     auto_connect_frameworks=False,auto_connect_arg_parser=False)
    assert os.environ['CLEARML_WORKER_ID'] == WORKER
    prior = task.get_parameters().get('General/inspect_prior')
    if prior:
        containers=api('GET','/containers/json?all=true')
        for item in containers:
            if item.get('Labels',{}).get('teacher1337.owner_task') == prior:
                print(item['Id'],api('GET','/containers/'+item['Id']+'/logs?stdout=true&stderr=true').decode(errors='replace'),flush=True)
        task.close()
        return
    uuids = subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines()
    assert len(uuids)==len(set(uuids))==4
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    assert not set(uuids).intersection(busy)
    root = Path('/clearml_agent_cache') / ('rbf1337-single-gpu-admission-'+task.id)
    root.mkdir(exist_ok=False)
    root.chmod(0o755)
    inputs=root/'input'
    inputs.mkdir()
    (inputs/'fixture').write_bytes(b'teacher1337 synthetic admission\n')
    (inputs/'restrict.py').write_text(task.get_parameters()['General/restriction_source'])
    (inputs/'child.py').write_text(CHILD)
    for path in inputs.iterdir(): path.chmod(0o444)
    inputs.chmod(0o555)
    host_root=HOST_CACHE+'/'+root.name
    version=api('GET','/version')
    report=dict(task_id=task.id,worker=WORKER,docker_version=version['Version'],slots=[],passed=False)
    def run_slot(slot):
        output=root/str(slot)
        output.mkdir(mode=0o755)
        os.chown(output,65534,65534)
        body=dict(Image=IMAGE,User='0',WorkingDir='/output',
                  Entrypoint=['/usr/bin/python3.12','-B','-c',LAUNCH],
                  Env=['NVIDIA_DRIVER_CAPABILITIES=compute,utility','PYTHONDONTWRITEBYTECODE=1','TMPDIR=/output','LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/nvidia/lib'],
                  Labels={'teacher1337.owner_task':task.id,'teacher1337.synthetic':'true'},
                  HostConfig=dict(NetworkMode='none',ReadonlyRootfs=True,CapDrop=['ALL'],CapAdd=['SETUID','SETGID'],
                                  SecurityOpt=['no-new-privileges'],ShmSize=268435456,Tmpfs={'/tmp':'rw,nosuid,nodev,size=268435456,mode=1777'},
                                  Binds=[host_root+'/input:/input:ro',host_root+'/'+str(slot)+':/output:rw'],
                                  DeviceRequests=[dict(Driver='nvidia',DeviceIDs=[uuids[slot]],Capabilities=[['gpu']])]))
        cid=api('POST','/containers/create',body)['Id']
        (root/(str(slot)+'-container.json')).write_text(json.dumps(dict(id=cid,configuration=body)))
        api('POST','/containers/'+cid+'/start')
        terminal=api('POST','/containers/'+cid+'/wait?condition=not-running')
        inspect=api('GET','/containers/'+cid+'/json')
        result=dict(slot=slot,container_id=cid,terminal=terminal,state=inspect['State'],uuid=uuids[slot])
        (root/(str(slot)+'-terminal.json')).write_text(json.dumps(result))
        logs=api('GET','/containers/'+cid+'/logs?stdout=true&stderr=true')
        (root/(str(slot)+'-container.log')).write_bytes(logs)
        print('slot',slot,'container logs',logs.decode(errors='replace'),flush=True)
        assert terminal['StatusCode']==0 and inspect['State']['ExitCode']==0,result
        raw=(output/'result.json').read_bytes()
        proof=json.loads(raw)
        assert proof['uuid']==uuids[slot]
        assert proof['fixture_SHA256']==hashlib.sha256((inputs/'fixture').read_bytes()).hexdigest()
        result.update(proof=proof,external_result_SHA256=hashlib.sha256(raw).hexdigest())
        return result
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(run_slot,i) for i in range(4)]
            for future in futures:
                report['slots'].append(future.result())
        report['passed']=True
    finally:
        (root/'report.json').write_text(json.dumps(report,indent=2))
        task.upload_artifact('single-gpu-admission',artifact_object=str(root/'report.json'),wait_on_upload=True)
    print(json.dumps(report),flush=True)
    task.close()

if __name__=='__main__':
    raise SystemExit('Disabled by user: dispatch only through the standard ClearML agent; Docker socket management is prohibited.')
    main()
