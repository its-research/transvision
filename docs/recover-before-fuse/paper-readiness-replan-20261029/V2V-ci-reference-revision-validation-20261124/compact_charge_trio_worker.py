def cpu_headroom():
    import time

    def snapshot():
        affinity = os.sched_getaffinity(0)
        times = {}
        with open('/proc/stat') as stream:
            for line in stream:
                columns = line.split()
                label = columns[0]
                if label.startswith('cpu') and label[3:].isdigit() and int(label[3:]) in affinity:
                    ticks = list(map(int, columns[1:9]))
                    times[label] = (sum(ticks), ticks[3])
        return times

    before = snapshot()
    time.sleep(2)
    after = snapshot()
    assert before and before.keys() == after.keys()
    return sum((idle - before[key][1]) / (total - before[key][0])
               for key, (total, idle) in after.items() if total > before[key][0])


def allocation(cpus, available, idle_cpus, units, per_rank_bytes):
    gib = 1024**3
    unit_bytes = min(available * 3 // 4, available - 4 * gib) // units
    # In addition to the rank workers, budget for their driver, manager,
    # resource tracker and launcher.
    width = min(32, (int(min(cpus, idle_cpus)) - units) // units,
                unit_bytes // per_rank_bytes - 4)
    if width < 8:
        raise ValueError(f'Insufficient shared A100 CPU or memory headroom: {cpus=} {available=} {idle_cpus=} {width=}')
    return dict(cpus=cpus, available=available, idle_cpus=idle_cpus, unit_bytes=unit_bytes,
                rank_bytes=unit_bytes // (width + 4), processes_per_unit=width)


def preserve_unit35(task, root):
    old = Task.get_task(task_id=PRIOR_TASK)
    assert str(old.status) == 'stopped'
    for pin in UNIT35:
        key = pin['key']
        # checked_download validates registered URI, size, EOF and SHA while streaming.
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            checked_download(old, key, pin, Path(temporary) / key)
    return publish(task, root, 'unit35-prior-artifact-readback',
                   dict(prior_task=PRIOR_TASK, artifacts=UNIT35, reused_for_recompute=False,
                        all_sha256_verified=True))


def execute(task, worker, root):
    from concurrent.futures import as_completed

    assert UNITS == PARALLEL_UNITS == (5, 23, 32)
    for name, (sha, b64) in FILES.items():
        data = gzip.decompress(base64.b64decode(b64, validate=True))
        assert hashlib.sha256(data).hexdigest() == sha and Path(name).name == name
        (root / name).write_bytes(data)
    sys.path.insert(0, str(root))
    from quartet_resources import resources
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MALLOC_ARENA_MAX='2')
    specs = {n: json.loads((root / f'unit{n}.json').read_bytes()) for n in UNITS}
    required = sum(s['archive']['bytes'] + 2 * s['database']['bytes'] for s in specs.values())
    assert shutil.disk_usage(root).free > required + 1024**3
    prior_sha = preserve_unit35(task, root)
    admission = allocation(*resources(), cpu_headroom(), len(UNITS), 1024**3)
    width = admission['processes_per_unit']
    os.environ['RBF_CHARGE_PROCESSES'] = str(width)
    print('CHARGE_TRIO_PREPARE', worker, UNITS, admission, flush=True)
    with ThreadPoolExecutor(max_workers=len(UNITS)) as pool:
        jobs = {pool.submit(prepare_unit, n, root): n for n in UNITS}
        controls = {jobs[j]: j.result() for j in as_completed(jobs)}
        peak = max(doc['new']['VmPeak'] for doc in controls.values())
        required_per_rank = peak * 5 // 4 + 64 * 1024**2
        cpus, available = resources()
        if cpus < width * len(UNITS):
            raise ValueError(f'CPU quota fell below the admitted worker count: {cpus=} {width=}')
        rank_bytes = min(admission['rank_bytes'],
                         min(available * 3 // 4, available - 4 * 1024**3) // (len(UNITS) * (width + 4)))
        if rank_bytes < required_per_rank:
            raise ValueError(f'Insufficient memory for profiled charge rank: {rank_bytes=} {required_per_rank=}')
        admission.update(rank_bytes=rank_bytes, profiled_peak_bytes=peak)
        proof = publish(task, root, 'trio-charge-control',
                        dict(task=task.id, worker=worker, units=controls, admission=admission,
                             processes_per_unit=width, unit35_readback_sha256=prior_sha,
                             full_unit_acceptance=False))
        print('CHARGE_TRIO_ADMITTED', worker, admission, proof, flush=True)
        jobs = {pool.submit(engine, 'full', n, root, rank_bytes): n for n in UNITS}
        for job in as_completed(jobs):
            n = jobs[job]
            report = job.result()
            assert len(report['rank_processes']) == width
            assert report['component_activations'] == controls[n]['activations']
            publish(task, root, f'unit{n}-activation-charges',
                    dict(report, unit=n, task=task.id, worker=worker,
                         archive=specs[n]['archive'], control_sha256=proof))
            print('Verified all committed event charges', n, flush=True)
    task.flush(wait_for_uploads=True)
