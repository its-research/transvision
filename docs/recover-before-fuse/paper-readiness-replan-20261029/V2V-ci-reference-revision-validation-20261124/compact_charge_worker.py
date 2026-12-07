def engine(mode,unit,root,limit=0):
    work = root/str(unit)
    manifest = root/f'unit{unit}.json'
    subprocess.run([sys.executable,'-Bu',str(root/'compact_charge_engine.py'),mode,str(work/'sequence.sqlite'),
                    str(manifest),str(work),FILES[manifest.name][0],str(limit)],check=True)
    return json.loads((work/(mode+'.json')).read_bytes())


def prepare_unit(unit,root):
    work = root/str(unit)
    work.mkdir()
    spec = json.loads((root/f'unit{unit}.json').read_bytes())
    pin = spec['archive']
    archive = work/'archive.tar.gz'
    checked_download(Task.get_task(task_id=pin['task']),pin['key'],pin,archive)
    print('CHARGE_ARCHIVE_VERIFIED',unit,flush=True)
    found = False
    with tarfile.open(archive,'r|gz') as bundle:
        for member in bundle:
            if member.name!=spec['database']['member']:
                continue
            assert not found and member.isfile() and member.size==spec['database']['bytes']
            with bundle.extractfile(member) as src,(work/'sequence.sqlite').open('xb') as out:
                shutil.copyfileobj(src,out,1024**2)
            found = True
    assert found
    archive.unlink()
    plan = engine('prepare',unit,root)
    old = engine('old',unit,root)
    new = engine('new',unit,root)
    for key in ('component','activations','charges','proof'):
        assert old[key]==new[key], (unit,key)
    assert old['activations']>=12 and new['charges']>0
    return dict(old=old,new=new,activations=plan['activations'],manifest=FILES[f'unit{unit}.json'][0],
                database_sha256=spec['database_sha256'])


def publish(task,root,key,report):
    path = root/(key+'.json')
    path.write_text(json.dumps(report,sort_keys=True)+'\n')
    assert task.upload_artifact(key,path,wait_on_upload=True)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(task,worker,root):
    from concurrent.futures import as_completed
    for name,(sha,b64) in FILES.items():
        data = gzip.decompress(base64.b64decode(b64,validate=True))
        assert hashlib.sha256(data).hexdigest()==sha and Path(name).name==name
        (root/name).write_bytes(data)
    sys.path.insert(0,str(root))
    from quartet_resources import plan,resources
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MALLOC_ARENA_MAX='2')
    specs = {n:json.loads((root/f'unit{n}.json').read_bytes()) for n in UNITS}
    required = sum(s['archive']['bytes']+s['database']['bytes'] for s in specs.values())
    assert shutil.disk_usage(root).free>required+1024**3
    print('CHARGE_QUARTET_PREPARE',worker,UNITS,resources(),flush=True)
    with ThreadPoolExecutor(max_workers=len(UNITS)) as pool:
        jobs = {pool.submit(prepare_unit,n,root):n for n in UNITS}
        controls = {jobs[j]:j.result() for j in as_completed(jobs)}
        admission = plan(*resources(),max(s['new']['VmPeak'] for s in controls.values()))
        proof = publish(task,root,'quartet-charge-control',dict(task=task.id,worker=worker,units=controls,
                        admission=admission,processes_per_unit=16,full_unit_acceptance=False))
        print('CHARGE_QUARTET_ADMITTED',worker,admission,proof,flush=True)
        jobs = {pool.submit(engine,'full',n,root,admission['rank_bytes']):n for n in UNITS}
        for job in as_completed(jobs):
            n = jobs[job]
            report = job.result()
            assert report['component_activations']==controls[n]['activations']
            publish(task,root,f'unit{n}-activation-charges',dict(report,unit=n,task=task.id,worker=worker,
                    archive=specs[n]['archive'],control_sha256=proof))
            print('Verified all committed event charges',n,flush=True)
    task.flush(wait_for_uploads=True)
