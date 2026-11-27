"""Run one source-bound wrapper in each isolated slot and register slot-level results."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlsplit


def fetch_assets(specs):
    headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
    files={}
    for unit,spec in specs.items():
        ref=spec['assets']
        a=Task.get_task(task_id=ref['task']).artifacts[ref['key']]
        assert (a.hash,a.size)==(ref['sha256'],ref['bytes']) and urlsplit(a.url)[:2]==('http','10.100.34.118:8081')
        with requests.get(a.url,headers=headers,allow_redirects=False,stream=True,timeout=(15,120)) as response:
            response.raise_for_status()
            data=response.raw.read(a.size+1)
        assert len(data)==a.size and hashlib.sha256(data).hexdigest()==a.hash
        for row in json.loads(data):
            path=Path(row['path'])
            assert path.is_absolute() and '..' not in path.parts
            assert str(path).startswith(('/Users/lbin/transvision/docs/recover-before-fuse/','/Volumes/Data/test/recover-before-fuse/'))
            raw=base64.b64decode(row['base64'],validate=True)
            assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
            assert files.setdefault(path,raw)==raw
    for path,raw in files.items():
        assert not any(p.is_symlink() for p in (path,*path.parents))
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream: stream.write(raw)
        assert path.read_bytes()==raw


def slot_process(unit,spec,device,directory,environment):
    assert str(Task.get_task(task_id=spec['draft_id']).status)=='created'
    wrapper=directory/'worker.py'
    path=directory/'outbox'
    path.mkdir()
    wrapper.write_text(SLOT_WORKERS[unit])
    assert sha(wrapper)==spec['slot_worker_sha256']
    env=dict(environment,CUDA_VISIBLE_DEVICES='GPU-'+device,V2V_SLOT_UUID=device,
             TMPDIR=str(directory),V2V_SLOT_EXPORT=str(path),PYTHONDONTWRITEBYTECODE='1')
    with (directory/'worker.log').open('xb') as log:
        return subprocess.run([sys.executable,'-Bu',str(wrapper)],stdout=log,stderr=subprocess.STDOUT,
                              env=env,cwd=directory).returncode


def finish_four(task,root,devices,env):
    specs={int(k):v for k,v in SLOTS.items()}
    assert list(specs)==[35,50,59,68] and len(set(devices))==4
    fetch_assets(specs)
    assignment=dict(zip(specs,devices))
    admission=root/'four-card-slot-admission.json'
    admission.write_text(json.dumps(assignment,sort_keys=True))
    assert task.upload_artifact('four-card-slot-admission',admission,wait_on_upload=True)
    slots={}
    for unit in specs:
        slots[unit]=root/f'slot-{unit}'
        slots[unit].mkdir()
    errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(slot_process,u,s,assignment[u],slots[u],env):u for u,s in specs.items()}
        for future in as_completed(futures):
            u=futures[future]
            slot=slots[u]
            spec=specs[u]
            try: code=future.result()
            except Exception as e:
                code=-1
                (slot/'launch-error.txt').write_text(str(e))
            pins={}
            for file in sorted((slot/'outbox').glob('*')):
                assert file.is_file() and file.name.startswith(f'unit{u}-')
                pins[file.name]=dict(bytes=file.stat().st_size,sha256=sha(file))
                assert task.upload_artifact(file.name,file,wait_on_upload=True)
            if (slot/'worker.log').is_file():
                assert task.upload_artifact(f'unit{u}-slot-log',slot/'worker.log',wait_on_upload=True)
            expected=set(spec['outputs'])
            ok=code==0 and set(pins)==expected
            terminal=dict(unit=u,exit_code=code,slot_passed=ok,gpu_uuid=assignment[u],source_task=spec['draft_id'],
                          source_worker_sha256=spec['draft_sha256'],runner_sha256=spec['runner_sha256'],
                          slot_worker_sha256=spec['slot_worker_sha256'],artifacts=pins)
            out=slot/'slot-terminal.json'
            out.write_text(json.dumps(terminal))
            assert task.upload_artifact(f'unit{u}-slot-terminal',out,wait_on_upload=True)
            if not ok: errors.append(u)
    if errors: raise RuntimeError(f'Slot failures {errors}')
