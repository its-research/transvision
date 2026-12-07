from concurrent.futures import ThreadPoolExecutor, as_completed


def read(path):
    return json.loads(path.read_bytes())


def store_json(path,data):
    with path.open('x') as target:
        json.dump(data,target,sort_keys=True,allow_nan=False)


def publish(task,key,path):
    assert task.upload_artifact(key,path,wait_on_upload=True)
    print('PAIR_ARTIFACT',key,flush=True)


def step(unit,stage,**data):
    print('PAIR_STEP '+json.dumps(dict(unit=unit,stage=stage,**data)),flush=True)


def prepare(unit,root,env):
    work = root/str(unit)
    work.mkdir()
    inputs = work/'inputs'
    inputs.mkdir()
    plan = PLANS[str(unit)]
    store_json(inputs/'source-plan.json',plan)
    (inputs/'decision.json').write_bytes((root/'decision.json').read_bytes())
    step(unit,'download')
    for name,ref in plan['registered'].items():
        assert Path(name).name==name
        checked_download(Task.get_task(task_id=ref['task']),ref['key'],ref,inputs/name)
    subprocess.run([sys.executable,'-Bu',str(root/f'verify_{unit}.py'),str(work)],env=env,check=True)
    proof = read(work/'source-verified.json')
    assert proof['unit']==unit and proof['database']==plan['database'] and proof['references']==plan['registered']
    (inputs/'archive.tar.gz').unlink()
    step(unit,'archive_verified',members=len(proof['members']),states=plan['expected_states'],events=plan['events'])
    sample = {}
    for mode in (('baseline','optimized') if unit==62 else ('optimized','baseline')):
        step(unit,'sample',mode=mode)
        target=work/(mode+'.json')
        subprocess.run([sys.executable,'-Bu',str(root/'quartet_kernel_control.py'),mode,
                        str(work/'original.sqlite'),str(target)],env=env,check=True)
        sample[mode]=read(target)
    a,b=sample['baseline']['result'],sample['optimized']['result']
    assert a==b and a['state_count']==64 and a['output_count']>0
    step(unit,'sample_matched',baseline=sample['baseline']['measured'],optimized=sample['optimized']['measured'])
    return dict(sample=sample,source=proof)


def full(unit,root,env,control_sha):
    work=root/str(unit)
    plan=PLANS[str(unit)]
    refs=plan['registered']
    review=refs['roundoff-review.json' if unit==80 else 'historical-ci-review.json']
    db=work/'original.sqlite'
    args=[sys.executable,'-Bu',str(root/'historical_fresh_driver.py'),'--database',str(db),
          '--output',str(work/'full'),'--readback',str(work/'inputs/archive-readback.json'),
          '--database-sha256',plan['database']['sha256'],'--sequence',SEQUENCE,'--reference',REV,
          '--manifest',MANIFEST,'--review',review['sha256']]
    with subprocess.Popen(args,env=env,stdout=subprocess.PIPE,text=True) as child:
        for line in child.stdout:
            try:
                data=json.loads(line)
            except ValueError:
                print('PAIR_DRIVER',unit,line.rstrip(),flush=True)
                continue
            step(unit,'fresh',**data)
        if child.wait()!=0:
            raise RuntimeError(f'Unit {unit} fresh-state verifier exited {child.returncode}')
    report=read(work/'full/result.json')
    r=report['result']
    e=report['parallel_execution']
    assert r['states']==plan['expected_states'] and r['events']==plan['events'] and r['stored_states_and_chosen_outputs_checked']
    assert e['workers_used']==16 and len({x['pid'] for x in e['shards']})==16 and e['rank_coverage_complete']
    if unit==62:
        expected=EXPECTED_62
        assert {k:v for k,v in r.items() if k!='max_abs_error'}=={k:v for k,v in expected.items() if k!='max_abs_error'}
        report['comparison_with_216']=dict(proof_sha256=PROOF_62,accepted_result=expected,
                                           observed_max_abs_error=r['max_abs_error'])
    report['control_sha256']=control_sha
    return report


def main():
    assert sys.platform=='linux' and __debug__ and tuple(map(int,PLANS))==PARALLEL_UNITS==(62,80)
    task=Task.init()
    worker=Task.get_task(task_id=task.id).data.last_worker
    assert worker==TARGET
    peers=Session().send_request('workers','get_all',json={})
    peers.raise_for_status()
    live=peers.json()['data']['workers']
    assert any(w['id']==worker and (w.get('task') or {}).get('id')==task.id for w in live)
    for peer in live:
        wid=peer['id']
        if wid!=worker and wid.startswith(worker.split(':')[0]+':') and (peer.get('task') or {}).get('id'):
            assert ':gpu' in wid and set(wid.rsplit(':gpu',1)[1].split(',')).isdisjoint(worker.rsplit(':gpu',1)[1].split(','))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             NUMEXPR_NUM_THREADS='1',MALLOC_ARENA_MAX='2',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(dir='/clearml_agent_cache',prefix='v2v-fresh-pair-') as tmp:
        root=Path(tmp)
        for name,(pin,body) in FILES.items():
            raw=gzip.decompress(base64.b64decode(body,validate=True))
            assert Path(name).name==name and hashlib.sha256(raw).hexdigest()==pin
            (root/name).write_bytes(raw)
        sys.path.insert(0,str(root))
        from quartet_resources import resources
        cpu,available=resources()
        assert cpu>=32
        disk=sum(p['database']['bytes']+sum(x['bytes'] for x in p['registered'].values()) for p in PLANS.values())
        assert shutil.disk_usage(root).free>disk+4*1024**3
        print('PAIR_PREPARE',task.id,worker,cpu,available,flush=True)
        with ThreadPoolExecutor(max_workers=len(PARALLEL_UNITS)) as pool:
            jobs={pool.submit(prepare,n,root,env):n for n in PARALLEL_UNITS}
            controls={jobs[j]:j.result() for j in as_completed(jobs)}
            cpu,available=resources()
            # Leave half of free memory for the other four-card group; allow for drivers and OS overhead.
            budget=min(available//2,48*1024**3)
            rank_limit=budget//40
            peak=max(x['sample']['optimized']['measured']['peak_virtual_kib']*1024 for x in controls.values())
            assert rank_limit>=peak*5//4+64*2**20
            env['QUARTET_RANK_AS']=str(rank_limit)
            control=root/'pair-fresh-control.json'
            store_json(control,dict(task=task.id,worker=worker,units=controls,processes_per_unit=16,
                                    cpu=cpu,available=available,rank_limit=rank_limit,reference_sha256=REV))
            control_sha=hashlib.sha256(control.read_bytes()).hexdigest()
            publish(task,control.stem,control)
            jobs={pool.submit(full,n,root,env,control_sha):n for n in PARALLEL_UNITS}
            errors=[]
            for job in as_completed(jobs):
                n=jobs[job]
                try:
                    report=job.result()
                    path=root/f'unit{n}-independent-fresh_state.json'
                    store_json(path,dict(report,task=task.id,worker=worker))
                    publish(task,path.stem,path)
                except Exception as exc:
                    errors.append((n,str(exc)))
            if errors:
                raise RuntimeError(errors)
        task.flush(wait_for_uploads=True)


if __name__=='__main__':
    main()
