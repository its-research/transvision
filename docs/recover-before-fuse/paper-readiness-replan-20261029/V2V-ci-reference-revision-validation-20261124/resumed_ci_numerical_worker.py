"""Numerical follow-up on immutable databases with a registered per-event charge proof."""


def run_review(task, root, unit, publish, admission_sha):
    source = REVIEWS[str(unit)]
    spec_text = source['manifest']
    spec = json.loads(spec_text)
    with tempfile.TemporaryDirectory(prefix=f'unit{unit}-',dir=root) as tmp:
        work = Path(tmp)
        manifest = work/'manifest.json'
        manifest.write_bytes(spec_text.encode())
        proof = work/'charges.json'
        pin = source['charge']
        checked_download(Task.get_task(task_id=pin['task']),pin['key'],pin,proof)
        charge = json.loads(proof.read_bytes())
        assert charge['task'] == pin['task'] and charge['unit'] == unit
        archive, db = work/'archive.tar.gz',work/'archive.sqlite'
        a = spec['archive']
        checked_download(Task.get_task(task_id=a['task']),a['key'],a,archive)
        with tarfile.open(archive,'r|gz') as bundle:
            found = False
            for member in bundle:
                if member.name != spec['database']['member']:
                    continue
                assert member.isfile() and not found and member.size == spec['database']['bytes']
                with bundle.extractfile(member) as stream, db.open('xb') as output:
                    shutil.copyfileobj(stream,output,1024**2)
                found = True
            assert found
        key = f'unit{unit}-resumed-ci-review'
        path = work/(key+'.json')
        run_checker(task,[root/'resumed_ci_case.py','--manifest',manifest,'--manifest-sha256',source['manifest_sha256'],
            '--charge-receipt',proof,'--charge-receipt-sha256',pin['sha256'],'--database',db,'--output',path],work,key,publish)
        report=json.loads(path.read_bytes())
        assert report['database_sha256']==charge['database_sha256'] and report['charge_receipt_sha256']==pin['sha256']
        report.update(task=task.id,admission_sha256=admission_sha)
        path.write_text(json.dumps(report,sort_keys=True,allow_nan=False)+'\n')
        with publish:
            assert task.upload_artifact(key,path,wait_on_upload=True)
        print('Resumed numerical review finished',unit,'triggering logical steps',report['nonpositive_logical_steps'],flush=True)
        if unit in (50,59,68):
            probe=root/'compare_retired_prefix_lookup.py'
            data=subprocess.check_output([sys.executable,'-Bu',str(probe),str(db),
                     '--database-sha256',spec['database_sha256']])
            measured=json.loads(data)
            assert measured['database_sha256']==spec['database_sha256'] and measured['verified_rows']>0
            measured.update(task=task.id,unit=unit,code_sha256=LOOKUP_SHA)
            probe_file=work/f'unit{unit}-retired-prefix-lookup.json'
            probe_file.write_text(json.dumps(measured,sort_keys=True,allow_nan=False)+'\n')
            with publish:
                assert task.upload_artifact(probe_file.stem,probe_file,wait_on_upload=True)



def run_resumed():
    assert __debug__ and sys.platform=='linux' and sys.version_info[:2]==(3,12)
    task=Task.init()
    worker=Task.get_task(task_id=task.id).data.last_worker
    assert worker in POOLS
    sample_sha=verify_predecessor()
    units=list(map(int,REVIEWS))
    assert 1<=len(units)<=4 and len(os.sched_getaffinity(0))>=len(units)
    with tempfile.TemporaryDirectory(prefix='v2v-resumed-ci-',dir='/clearml_agent_cache') as tmp:
        root=Path(tmp)
        extract_package(root)
        code=base64.b64decode(RESUMED_CASE,validate=True)
        assert hashlib.sha256(code).hexdigest()==RESUMED_CASE_SHA
        (root/'resumed_ci_case.py').write_bytes(code)
        if any(n in (50,59,68) for n in units):
            lookup=base64.b64decode(LOOKUP_CODE,validate=True)
            assert hashlib.sha256(lookup).hexdigest()==LOOKUP_SHA
            (root/'compare_retired_prefix_lookup.py').write_bytes(lookup)
        specs=[json.loads(s['manifest']) for s in REVIEWS.values()]
        assert shutil.disk_usage(root).free > sum(s['database']['bytes']+s['archive']['bytes'] for s in specs)+128*1024**2
        publish=Lock()
        catalog=json.loads((root/'direct-ci-catalog.json').read_bytes())
        assert hashlib.sha256((root/'direct-ci-catalog.json').read_bytes()).hexdigest()==CATALOG_SHA
        control=next(row for row in catalog['units'] if row['production_manifest_sha256']==PREFILTER_SHA)
        admission=root/'resumed-ci-admission.json'
        run_checker(task,[root/'direct_ci_case.py','--catalog-sha256',CATALOG_SHA,
                    '--unit',control['unit'],'--qualify','--output',admission],root,'resumed-ci-admission',publish)
        evidence=json.loads(admission.read_bytes())
        assert evidence['manifest']==PREFILTER_SHA and set(evidence['full_witnesses']['reports'])=={'34','43'}
        assert all(v['all_nine_means_and_full_covariance_match_QR'] is True for v in evidence['full_witnesses']['reports'].values())
        evidence.update(task=task.id,worker=worker,sample_sha256=sample_sha,units=units)
        admission.write_text(json.dumps(evidence,sort_keys=True,allow_nan=False)+'\n')
        admission_sha=hashlib.sha256(admission.read_bytes()).hexdigest()
        assert task.upload_artifact('resumed-ci-admission',admission,wait_on_upload=True)
        print('Starting resumed numerical checks',units,worker,'qualified witness',sample_sha,flush=True)
        with ThreadPoolExecutor(len(units)) as pool:
            jobs=[pool.submit(run_review,task,root,n,publish,admission_sha) for n in units]
            for job in as_completed(jobs):
                job.result()
    task.flush(wait_for_uploads=True)
    task.mark_completed()


if __name__=='__main__':
    run_resumed()
