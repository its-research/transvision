"""Stage four units serially on native disk, then isolate each transaction on its own UUID."""
import ast
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.parse import urlsplit


def download_registered(ref,target):
    a=Task.get_task(task_id=ref['task']).artifacts[ref['key']]
    assert (a.size,a.hash)==(ref['bytes'],ref['sha256']) and urlsplit(a.url)[:2]==('http','10.100.34.118:8081')
    headers=Session().add_auth_headers({'Accept-Encoding':'identity'})
    with requests.get(a.url,headers=headers,allow_redirects=False,stream=True,timeout=(15,120)) as response,target.open('xb') as out:
        response.raise_for_status()
        for data in response.iter_content(1024**2):
            assert out.tell()+len(data)<=a.size
            out.write(data)
    assert target.stat().st_size==a.size and sha(target)==a.hash


def install_assets(rows):
    for r in rows:
        p=Path(r['path'])
        assert p.is_absolute() and '..' not in p.parts
        assert str(p).startswith(('/Users/lbin/transvision/docs/recover-before-fuse/','/Volumes/Data/test/recover-before-fuse/'))
        assert not any(q.is_symlink() for q in (p,*p.parents))
        data=base64.b64decode(r['base64'],validate=True)
        assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256']
        assert ASSET_SHA[str(p)]==r['sha256']
        if not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('xb') as out: out.write(data)
        assert sha(p)==r['sha256']


def stage14(root,d,s):
    pack=d/'template.tar.gz'
    download_registered(s['package'],pack)
    template=d/'template'
    extract(pack,template)
    node=ast.parse((template/'unit14-native-production-root-unsubmitted-candidate.py').read_bytes())
    plan=next(ast.literal_eval(n.value) for n in node.body if isinstance(n,ast.Assign) and n.targets[0].id=='PLAN')
    install_assets(plan['nominal_original_path_assets'])
    reopen=d/'reopen'
    shutil.copytree(root/'runtime',reopen/'runtime')
    for name,text in EMBEDDED14.items():
        path=d/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(base64.b64decode(text,validate=True))
    assert sha(d/'run_slot.py')==s['runner_sha256']
    archive=d/'registered-event272.tar.gz'
    download_registered(s['checkpoint'],archive)
    database=d/'original.sqlite'
    with tarfile.open(archive) as t:
        member=t.getmember(s['member'])
        assert member.isfile() and member.size==s['original_database']['bytes']
        with t.extractfile(member) as src,database.open('xb') as dst:
            shutil.copyfileobj(src,dst,1024**2)
    assert sha(database)==s['original_database']['sha256']
    return [sys.executable,'-Bu',str(d/'run_slot.py'),'--template',str(template),'--reopen',str(reopen),
            '--database',str(database),'--runtime',str(reopen/'runtime'),'--runtime-manifest',str(d/'actual-production-runtime-manifest'),
            '--inputs',str(root/'seed1337'),'--output',str(d/'output'),'--execute-one-event']


def stage53(root,d,s):
    base=d/'inputs.tar.gz'
    overlay=d/'overlay.tar.gz'
    download_registered(s['base'],base)
    download_registered(s['package'],overlay)
    inputs=d/'inputs'
    extract(base,inputs)
    with tarfile.open(overlay) as t: t.extractall(inputs,filter='data')
    assets=d/'assets.json'
    download_registered(s['nominal'],assets)
    install_assets(json.loads(assets.read_bytes()))
    runner=inputs/'candidate53/run_event68_worker.py'
    assert sha(runner)==s['original_runner_sha256']
    raw=runner.read_text()
    assert raw.count(FOUR_CARD_ASSERTION)==1
    text=raw.replace(FOUR_CARD_ASSERTION,SLOT_ASSERTION)
    assert hashlib.sha256(text.encode()).hexdigest()==s['runner_sha256']
    run=runner.with_name('run_slot.py')
    with run.open('x') as out: out.write(text)
    database=inputs/'source53.sqlite'
    assert sha(database)==s['original_database']['sha256']
    return [sys.executable,'-Bu',str(run),'--source',str(database),'--cache',str(inputs/'cache'),
            '--checkpoint',str(inputs/'checkpoint'),'--docs',str(inputs/'docs'),'--output',str(d/'output'),'--execute-one-event']


def execute_one(root,u,s,cmd,device,env):
    d=root/f'slot-{u}'
    child=dict(env,CUDA_VISIBLE_DEVICES='GPU-'+device,V2V_SLOT_UUID=device,
               V2V_SLOT_EXPORT=str(d/'output'),TMPDIR=str(d))
    child.update(s.get('numeric_environment',{}))
    assert str(Task.get_task(task_id=s['draft_id']).status) in s['allowed_states']
    with (d/'worker.log').open('xb') as out:
        return subprocess.run(cmd,cwd=d,env=child,stdout=out,stderr=subprocess.STDOUT).returncode


def finish_four(task,root,devices,env):
    assert len(set(devices))==4
    specs={int(k):v for k,v in SLOTS.items()}
    assert set(specs)=={14,41,43,53}
    assignments=dict(zip(specs,devices))
    commands={}
    for u,s in specs.items():
        d=root/f'slot-{u}'
        if u==41:
            commands[u]=stage_slot(task,root,u,s,{})
            continue
        d.mkdir()
        if u==14: commands[u]=stage14(root,d,s)
        elif u==53: commands[u]=stage53(root,d,s)
        else:
            wrapper=d/'slot43.py'
            wrapper.write_text(SOURCE43)
            assert sha(wrapper)==s['slot_worker_sha256']
            commands[u]=[sys.executable,'-Bu',str(wrapper),'--batch-root',str(root),'--slot-dir',str(d),'--output',str(d/'output')]
    admission=root/'four-card-slot-admission.json'
    admission.write_text(json.dumps(assignments,sort_keys=True))
    assert task.upload_artifact('four-card-slot-admission',admission,wait_on_upload=True)
    failures=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(execute_one,root,u,s,commands[u],assignments[u],env):u for u,s in specs.items()}
        for future in as_completed(futures):
            u=futures[future]; s=specs[u]; d=root/f'slot-{u}'
            try: code=future.result()
            except Exception as e:
                code=-1
                (d/'launch-error.txt').write_text(str(e))
            pins={}
            if (d/'worker.log').exists():
                assert task.upload_artifact(f'unit{u}-slot-log',d/'worker.log',wait_on_upload=True)
            for name in s['outputs']:
                path=d/'output'/name
                if path.is_file():
                    pins[name]=dict(bytes=path.stat().st_size,sha256=sha(path))
                    key=name if u==43 else f'unit{u}-{name}'
                    assert task.upload_artifact(key,path,wait_on_upload=True)
            ok=code==0 and set(pins)==set(s['outputs'])
            receipt=dict(unit=u,exit_code=code,slot_passed=ok,gpu_uuid=assignments[u],source_task=s['draft_id'],
                         source_worker_sha256=s['draft_sha256'],slot_worker_sha256=s.get('slot_worker_sha256',s['runner_sha256']),input_sha256=s['sha256'],runner_sha256=s['runner_sha256'],artifacts=pins)
            path=d/'slot-terminal.json'
            path.write_text(json.dumps(receipt))
            assert task.upload_artifact(f'unit{u}-slot-terminal',path,wait_on_upload=True)
            if not ok: failures.append(u)
    if failures: raise RuntimeError(f'Slot failures {failures}')
