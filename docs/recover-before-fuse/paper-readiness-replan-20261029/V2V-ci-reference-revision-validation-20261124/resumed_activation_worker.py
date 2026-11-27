"""Remote entry point, packaged with the registered archive and source identities."""
from concurrent.futures import ThreadPoolExecutor


def run_unit(unit, root):
    manifest = root/f'unit{unit}.json'
    spec = json.loads(manifest.read_bytes())
    pin = spec['archive']
    with tempfile.TemporaryDirectory(prefix=f'unit{unit}-',dir=root) as tmp:
        work = Path(tmp)
        archive, db = work/'archive.tar.gz', work/'sequence.sqlite'
        producer = Task.get_task(task_id=pin['task'])
        checked_download(producer,pin['key'],pin,archive)
        with tarfile.open(archive,'r|gz') as bundle:
            found = False
            for member in bundle:
                if member.name != spec['database']['member']:
                    continue
                assert not found and member.isfile() and member.size == spec['database']['bytes']
                with bundle.extractfile(member) as src, db.open('xb') as target:
                    shutil.copyfileobj(src,target,1024**2)
                found = True
            assert found
        print('Extracted registered database',unit,flush=True)
        raw = subprocess.check_output([sys.executable,'-Bu',str(root/'replay_activation_charges.py'),
            '--manifest',str(manifest),'--manifest-sha256',FILES[manifest.name][0],'--database',str(db)])
        result = json.loads(raw)
        assert result['events'] == spec['case']['events'] and result['database_sha256'] == spec['database_sha256']
        assert result['full_unit_acceptance'] is False
        return dict(unit=unit,archive=pin,**result)


def main():
    assert __debug__ and sys.platform == 'linux'
    task = Task.init()
    worker = Task.get_task(task_id=task.id).data.last_worker
    assert worker in WORKERS
    with tempfile.TemporaryDirectory(prefix='v2v-resumed-charges-',dir='/clearml_agent_cache') as tmp:
        root = Path(tmp)
        for name,(sha,b64) in FILES.items():
            data = gzip.decompress(base64.b64decode(b64,validate=True))
            assert hashlib.sha256(data).hexdigest() == sha and Path(name).name == name
            (root/name).write_bytes(data)
        specs = [json.loads((root/f'unit{n}.json').read_bytes()) for n in UNITS]
        required = sum(s['archive']['bytes']+s['database']['bytes'] for s in specs)
        assert shutil.disk_usage(root).free > required + 64*1024**2
        from concurrent.futures import as_completed
        with ThreadPoolExecutor(len(UNITS)) as pool:
            jobs = [pool.submit(run_unit,n,root) for n in UNITS]
            errors = []
            for job in as_completed(jobs):
                try:
                    report = job.result()
                except Exception as exc:
                    errors.append(str(exc))
                    continue
                unit = report['unit']
                path = root/f'unit{unit}-activation-charges.json'
                path.write_text(json.dumps(dict(report,task=task.id,worker=worker),sort_keys=True)+'\n')
                assert task.upload_artifact(path.stem,path,wait_on_upload=True)
                print('Verified all committed event charges',unit,flush=True)
            if errors:
                raise RuntimeError(errors)


if __name__ == '__main__':
    main()
