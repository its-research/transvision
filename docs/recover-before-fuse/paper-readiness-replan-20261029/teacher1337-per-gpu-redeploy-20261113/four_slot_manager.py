"""Own four task-specific sibling containers under a single ClearML worker."""
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

from clearml import Task
from clearml.config import config

IMAGE = 'gitlab.zhht.ai.com:5000/aitech/ultralytics_rfdetr@sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
HOST_CACHE = '/home/ai-admin/.clearml/cache'
STOP = threading.Event()

class DockerConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect('/var/run/docker.sock')

def api(method, path, payload=None):
    connection = DockerConnection('localhost', timeout=60)
    try:
        connection.request(method,path,body=json.dumps(payload) if payload is not None else None,
                           headers={'Content-Type':'application/json'})
        response=connection.getresponse()
        raw=response.read()
        assert 200<=response.status<300,(path,response.status,raw[:1000])
        return raw if '/logs?' in path else (json.loads(raw) if raw else None)
    finally:
        connection.close()

def save(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(path)

def main():
    task=Task.init(project_name='Thesis/Recover-Before-Fuse/Diagnostics',
                   task_name='teacher1337 four single-GPU task manager',
                   auto_connect_frameworks=False,auto_connect_arg_parser=False)
    worker=os.environ['CLEARML_WORKER_ID']
    assert worker=='10.100.34.18-A100:gpu0,1,2,3'
    batch=json.loads(task.get_parameters()['General/batch'])
    assert len(batch)==4 and len({r['sequence'] for r in batch})==4
    uuids=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines()
    assert len(uuids)==len(set(uuids))==4
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    assert not set(uuids).intersection(busy)
    root=Path('/clearml_agent_cache')/('rbf1337-manager-'+task.id)
    root.mkdir(exist_ok=False)
    # The child preparation process receives credentials through a root-only
    # configuration file. The restricted numeric process cannot read it.
    credentials={key:os.environ.get(env) or config.get('api.credentials.'+key)
                 for key,env in [('access_key','CLEARML_API_ACCESS_KEY'),('secret_key','CLEARML_API_SECRET_KEY')]}
    assert all(credentials.values())
    config_path=root/'clearml.conf'
    config_path.write_text(json.dumps({'api':{'api_server':'http://10.100.35.118:8008',
                                            'web_server':'http://10.100.34.118:8080',
                                            'files_server':'http://10.100.34.118:8081',
                                            'credentials':credentials}}))
    config_path.chmod(0o600)
    containers={}
    lock=threading.Lock()
    def stop_handler(signum, frame):
        STOP.set()
    signal.signal(signal.SIGTERM,stop_handler)
    signal.signal(signal.SIGINT,stop_handler)
    def run_slot(slot, spec):
        child=Task.get_task(task_id=spec['task_id'])
        assert str(child.status)=='created'
        assert child.parent==task.id
        directory=root/spec['sequence']
        directory.mkdir()
        entry=directory/'entry.py'
        source=child.data.script.diff
        import hashlib
        assert hashlib.sha256(source.encode()).hexdigest()==spec['entry_SHA256']
        entry.write_text(source)
        entry.chmod(0o444)
        output_name='rbf1337-'+spec['sequence']+'-output-'+child.id
        output=Path('/clearml_agent_cache')/output_name
        output.mkdir(exist_ok=False)
        host_directory=HOST_CACHE+'/'+root.name+'/'+spec['sequence']
        body=dict(Image=IMAGE,WorkingDir='/output',
                  Entrypoint=['/bin/sh','-c',
                    'python3 -m pip install --disable-pip-version-check clearml==2.1.5 && exec python3 -u /entry.py'],
                  Env=['CLEARML_TASK_ID='+child.id,'CLEARML_WORKER_ID='+worker,
                       'CLEARML_CONFIG_FILE=/run/teacher-clearml.conf','CLEARML_AGENT_FORCE_TASK_INIT=0',
                       'RBF_ASSIGNED_GPU_UUID='+uuids[slot],
                       'NVIDIA_DRIVER_CAPABILITIES=compute,utility',
                       'LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/nvidia/lib',
                       'PYTHONDONTWRITEBYTECODE=1','TMPDIR=/output'],
                  Labels={'teacher1337.owner_task':task.id,'teacher1337.sequence':spec['sequence']},
                  HostConfig=dict(ShmSize=1073741824,
                    Binds=[HOST_CACHE+':/clearml_agent_cache:rw',HOST_CACHE+'/'+output_name+':/output:rw',
                           host_directory+'/entry.py:/entry.py:ro',
                           HOST_CACHE+'/'+root.name+'/clearml.conf:/run/teacher-clearml.conf:ro'],
                    DeviceRequests=[dict(Driver='nvidia',DeviceIDs=[uuids[slot]],Capabilities=[['gpu']])]))
        cid=api('POST','/containers/create',body)['Id']
        with lock: containers[slot]=cid
        save(directory/'container.json',dict(id=cid,task_id=child.id,uuid=uuids[slot],configuration=body))
        if STOP.is_set():
            raise RuntimeError('Manager stopped before child start')
        child.mark_started(force=True)
        api('POST','/containers/'+cid+'/start')
        last_log=b''
        while True:
            state=api('GET','/containers/'+cid+'/json')['State']
            save(directory/'state.json',state)
            logs=api('GET','/containers/'+cid+'/logs?stdout=true&stderr=true&tail=100')
            if logs!=last_log:
                (directory/'recent-container.log').write_bytes(logs)
                print(spec['sequence'],logs.decode(errors='replace')[-4000:],flush=True)
                last_log=logs
            if not state['Running']:
                break
            if STOP.wait(30):
                api('POST','/containers/'+cid+'/stop?t=30')
        full_logs=api('GET','/containers/'+cid+'/logs?stdout=true&stderr=true')
        (directory/'container.log').write_bytes(full_logs)
        save(directory/'terminal.json',dict(state=state,task_id=child.id,container_id=cid,slot=slot,uuid=uuids[slot]))
        task.upload_artifact(spec['sequence']+'-terminal',artifact_object=str(directory/'terminal.json'),wait_on_upload=True)
        task.upload_artifact(spec['sequence']+'-container-log',artifact_object=str(directory/'container.log'),wait_on_upload=True)
        child.reload()
        if state['ExitCode'] and str(child.status) not in ('failed','stopped'):
            child.mark_failed(force=True,status_message='Single-GPU container exit '+str(state['ExitCode']))
        return dict(sequence=spec['sequence'],task_id=child.id,state=state)
    results=[]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(run_slot,i,spec) for i,spec in enumerate(batch)]
            for future in concurrent.futures.as_completed(futures):
                results.append(future.result())
                save(root/'results.json',results)
    finally:
        for cid in containers.values():
            state=api('GET','/containers/'+cid+'/json')['State']
            if state['Running']:
                api('POST','/containers/'+cid+'/stop?t=30')
        save(root/'results.json',results)
        task.upload_artifact('batch-container-results',artifact_object=str(root/'results.json'),wait_on_upload=True)
    assert len(results)==4 and all(r['state']['ExitCode']==0 for r in results)
    task.close()

if __name__=='__main__':
    raise SystemExit('Disabled by user: dispatch only through the standard ClearML agent; Docker socket management is prohibited.')
    main()
