"""Build the four-unit acceptance worker from the registered historical batch."""
import ast

from build_revised_fresh import sources
from prepare_control_census import ROOT, digest
from prepare_logged_fresh62 import rank_files
from start_revised_structure_causal import replace_once as once

UNITS=(44,71,75,78)
BASE_PIN='04e92a5cb96ac0d4dc941fc90a65a740ebda16deb6d84e503ee2ceb80b6fed1e'


def runtime_files():
    files=sources()
    files.pop('revised_fresh_driver.py')
    files['historical_fresh_driver.py']=(ROOT/'historical_fresh_driver.py').read_text()
    rank_files(files)
    driver=files['historical_fresh_driver.py']
    assert driver.count('== 8')==2
    driver=driver.replace('== 8','== 16').replace('workers=8','workers=16')
    files['historical_fresh_driver.py']=once(driver,"    assert result['sequence']", """    execution['kernel_adapter_sha256']=file_sha256(oracle.with_name('quartet_prefix_kernel.py'))
    execution['kernel_loader_sha256']=file_sha256(oracle.with_name('bounded_kernel_oracle.py'))
    assert result['sequence']""")
    loader=(ROOT.parent.parent/'V2V-unit77-216-preparation-20261126/bounded_kernel_oracle.py').read_text()
    assert digest(loader.encode())=='cd37075af1c8de2da36136cfb394377015741a26bda6ddc7ade940b2ba975eb5'
    oracle=digest(files['revised_oracle.py'].encode())
    files['bounded_kernel_oracle.py']=once(loader,'323d158666c892b70e469ab3d897539e6a4638efa991373b39924349b3910865',oracle)
    from quartet_profiles import kernel_source
    files['quartet_prefix_kernel.py']=kernel_source()
    files['quartet_resources.py']=(ROOT/'quartet_resources.py').read_text()
    engine=files['parallel_fresh_state.py']
    files['parallel_fresh_state.py']=once(engine,'    module = load_frozen_oracle(oracle_path, oracle_sha256)',"""    from quartet_resources import apply_limit
    from bounded_kernel_oracle import load_memory_bounded_oracle
    from quartet_prefix_kernel import install
    apply_limit(int(os.environ['QUARTET_RANK_AS']))
    module = load_memory_bounded_oracle(oracle_path, oracle_sha256)
    install(module)""")
    engine=files['parallel_fresh_state.py']
    engine=once(engine,'import re\n','import re\nimport resource\n')
    engine=once(engine,"pid=os.getpid(),progress=dict(self._counts)",
                "pid=os.getpid(),progress=dict(self._counts),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss")
    files['parallel_fresh_state.py']=once(engine,'                if progress is not None:',"""                event['rank_totals']={k:expected[k+'_by_rank'][rank] for k in ('events','states','predictions')}
                if progress is not None:""")
    return files


def build(parent_source,worker_ids,profile_ref,peak_bytes):
    assert digest(parent_source.encode())==BASE_PIN
    keys=('task','key','sha256','bytes')
    assert set(profile_ref)==set(keys)
    profile_ref={k:profile_ref[k] for k in keys}
    files=runtime_files()
    s=parent_source
    tree=ast.parse(s)
    loop,=[n for n in ast.walk(tree) if isinstance(n,ast.For) and ast.unparse(n.target)=='(name, text)']
    s=once(s,ast.get_source_segment(s,loop.iter.func.value),repr(files))
    guard="    assert worker in ('10.100.34.18-A100:gpu0,1,2,3', '10.100.34.18-A100:gpu4,5,6,7') and not sys.flags.optimize"
    s=once(s,guard,f'    assert worker in {tuple(worker_ids)!r} and not sys.flags.optimize')
    # Match the originally pinned five fields when reopening the baseline control.
    marker="    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')"
    s=once(s,marker,marker+"\n    env.update(MALLOC_ARENA_MAX='2',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')")
    pid_log="        try:\n            for line in iter(process.stdout.readline,b''):"
    s=once(s,pid_log,"""        from threading import Event, Thread
        from quartet_resources import report_process
        stop = Event()
        monitor = Thread(target=report_process,args=(process.pid,unit,kind,stop),daemon=True)
        monitor.start()
        print('QUARTET_PROCESS',unit,kind,process.pid,flush=True)
"""+pid_log)
    s=once(s, '        finally:process.stdout.close()', '''        finally:
            stop.set()
            monitor.join()
            process.stdout.close()''')
    start=s.index('                with tarfile.open(a) as tar:')
    end=s.index('                with closing(sqlite3',start)
    s=s[:start]+'''                found=False
                database_hash=hashlib.sha256()
                with tarfile.open(a,'r|gz') as tar:
                    for m in tar:
                        if m.name!=p['member']:
                            continue
                        assert not found and m.isfile() and m.size==p['bytes']
                        with tar.extractfile(m) as inp,db.open('xb') as dst:
                            for block in iter(lambda:inp.read(2**20),b''):
                                database_hash.update(block)
                                dst.write(block)
                        found=True
                assert found and db.stat().st_size==p['bytes'] and database_hash.hexdigest()==p['sha256']
                a.unlink()
'''+s[end:]
    old="                for k in ('structure','causal','conditional_action_search','fresh_state'):"
    s=once(s,old,'''                def check(k,limit):
                    runner=str(root/'quartet_resources.py')''')
    s=once(s,'                    rc=cpu4_stream(args,env,d,log,n,k)',
           "                    rc=cpu4_stream([runner,str(limit),*args],env,d,log,n,k)")
    s=once(s,"errors.append((n,k,rc));print(log.read_text()[-1600:],flush=True);continue",
           "raise RuntimeError(f'unit {n} {k} exited {rc}; see registered log')")
    after="                    print(n,k,'verified',flush=True)"
    s=once(s,after,after+'''
                for group in budget['semantic_groups']:
                    limit=(budget['unit_bytes']-2**29)//len(group)
                    with ThreadPoolExecutor(max_workers=len(group)) as checks:
                        jobs=[checks.submit(check,k,limit) for k in group]
                        for job in as_completed(jobs):job.result()
                # The driver only coordinates shards. Each of its 16 worker
                # processes also installs its own smaller address-space cap.
                check('fresh_state',budget['rank_bytes'])
''')
    start=s.index('    gib = 1024**3\n')
    end=s.index('    with ThreadPoolExecutor(max_workers=width)',start)
    s=s[:start]+'''    sys.path.insert(0,str(root))
    from quartet_resources import plan,resources
    control=root/'quartet-profile.json'
    download_registered(PROFILE_REF,control)
    reports=json.loads(control.read_bytes())
    assert reports['task']==PROFILE_REF['task'] and not reports['production_acceptance']
    assert reports['source_pins']['quartet_prefix_kernel.py']==sha(root/'quartet_prefix_kernel.py')
    assert all(reports['units'][str(s['unit'])]['readback']==s['readback'] for s in SPECS)
    assert all(r['baseline']['result']==r['optimized']['result'] for r in reports['units'].values())
    peak=max(r['optimized']['measured']['peak_virtual_kib'] for r in reports['units'].values())*1024
    assert peak==PROFILE_PEAK
    budget=plan(*resources(),peak)
    env['QUARTET_RANK_AS']=str(budget['rank_bytes'])
    width=len(PARALLEL_UNITS)
    print('QUARTET_ADMISSION',json.dumps(budget),flush=True)
    assert task.upload_artifact('quartet-resource-plan',dict(budget,profile=PROFILE_REF,units=PARALLEL_UNITS,worker=os.environ['CLEARML_WORKER_ID']),wait_on_upload=True)
'''+s[end:]
    # Keep the native disk reserve and source hash checks at the worker entry.
    source="PROFILE_REF="+repr(profile_ref)+"\nPROFILE_PEAK="+repr(peak_bytes)+"\n"+s
    compile(source,'optimized_historical_quartet.py','exec')
    return source
