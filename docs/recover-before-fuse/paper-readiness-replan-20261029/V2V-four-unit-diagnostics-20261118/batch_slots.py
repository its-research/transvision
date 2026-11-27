"""Stage the original diagnostic inputs and supervise four isolated event runners."""
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlsplit


def stage_slot(task, root, unit, spec, assets):
    name = f"unit{unit}-event{spec['event']}-inputs"
    source = Task.get_task(task_id=spec['source_task'])
    artifact = source.artifacts[name]
    assert (artifact.size, artifact.hash) == (spec['bytes'], spec['sha256'])
    assert urlsplit(artifact.url)[:2] == ('http', '10.100.34.118:8081')
    slot = root / f'slot-{unit}'
    slot.mkdir()
    archive = slot / 'bundle.tar.gz'
    headers = Session().add_auth_headers({'Accept-Encoding': 'identity'})
    with requests.get(artifact.url, headers=headers, stream=True, allow_redirects=False,
                      timeout=(15, 120)) as response, archive.open('xb') as out:
        response.raise_for_status()
        for block in response.iter_content(1024**2):
            assert out.tell() + len(block) <= artifact.size
            out.write(block)
    assert archive.stat().st_size == artifact.size and sha(archive) == artifact.hash
    extract(archive, slot / 'inputs')
    candidate = slot / 'inputs' / f'candidate{unit}'
    binding = json.loads((candidate / 'source-binding.json').read_bytes())
    assert binding['unit_index'] == unit and binding['event_ordinal'] == spec['event']
    seed = binding['original_inputs']
    assert (seed['name'], seed['sha256']) == (spec['seed'], spec['seed_sha256'])
    assert sha(root / (seed['name'] + '.tar.gz')) == spec['seed_sha256']
    for item in json.loads((candidate / 'nominal-assets.json').read_bytes()):
        target = Path(item['path'])
        assert target.is_absolute() and '..' not in target.parts
        assert str(target).startswith(('/Volumes/Data/test/recover-before-fuse/', '/Users/lbin/transvision/docs/recover-before-fuse/'))
        assert not any(p.is_symlink() for p in (target, *target.parents))
        raw = base64.b64decode(item['base64'], validate=True)
        assert len(raw) == item['bytes'] and hashlib.sha256(raw).hexdigest() == item['sha256']
        if target in assets:
            assert assets[target] == item['sha256']
        elif target.exists():
            assert sha(target) == item['sha256']
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as dst:
                dst.write(raw)
        assert sha(target) == item['sha256']
        assets[target] = item['sha256']
    runner = candidate / f"run_event{spec['event']}_worker.py"
    assert sha(runner) == spec['original_runner_sha256']
    source_text = runner.read_text()
    assert source_text.count(FOUR_CARD_ASSERTION) == 1
    adapted = source_text.replace(FOUR_CARD_ASSERTION, SLOT_ASSERTION)
    assert hashlib.sha256(adapted.encode()).hexdigest() == spec['runner_sha256']
    run_path = candidate / 'run_bound_slot.py'
    with run_path.open('x') as out:
        out.write(adapted)
    # Staging has its own verified archive, SQLite and paired historical-chain checks.
    subprocess.run([sys.executable, '-Bu', str(candidate / 'stage_worker_database.py'),
                    '--binding', str(candidate / 'source-binding.json'),
                    '--output', str(slot / 'verified-database')], check=True)
    assert task.upload_artifact(f'unit{unit}-source-readback',
                                slot / 'verified-database/verified.json', wait_on_upload=True)
    return [sys.executable, '-Bu', str(run_path), '--source', str(slot / 'verified-database/sequence-0.sqlite'),
            '--seed-inputs', str(root / seed['name']), '--output', str(slot / 'output'), '--execute-one-event']


def run_slot(root, unit, physical_uuid, command, environment):
    gpu_uuid = 'GPU-' + physical_uuid
    child_env = dict(environment, CUDA_VISIBLE_DEVICES=gpu_uuid, V2V_SLOT_UUID=physical_uuid)
    slot = root / f'slot-{unit}'
    with (slot / 'diagnostic.log').open('xb') as log:
        proc = subprocess.run(command, env=child_env, stdout=log, stderr=subprocess.STDOUT)
    return proc.returncode


def finish_four(task, root, devices, env):
    specs = {int(k): v for k, v in SLOTS.items()}
    assert len(set(devices)) == len(devices) == len(specs) == 4
    assert shutil.disk_usage(root).free > sum(s['copy_and_source_bytes'] for s in specs.values())
    commands, assets = {}, {}
    for unit, spec in specs.items():
        commands[unit] = stage_slot(task, root, unit, spec, assets)
    assignment = dict(zip(specs, devices))
    binding = root / 'four-card-slot-admission.json'
    binding.write_text(json.dumps(assignment, sort_keys=True))
    assert task.upload_artifact('four-card-slot-admission', binding, wait_on_upload=True)
    errors = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_slot, root, unit, device, commands[unit], env): unit
                   for unit, device in assignment.items()}
        for future in as_completed(futures):
            unit = futures[future]
            spec = specs[unit]
            slot = root / f'slot-{unit}'
            try:
                code = future.result()
                assert task.upload_artifact(f"unit{unit}-event{spec['event']}-log", slot/'diagnostic.log', wait_on_upload=True)
                names = ('transaction-start.json', 'terminal.json', 'audit.json', 'prediction.json', 'diagnostic-copy.sqlite')
                pins = {}
                for name in names:
                    path = slot / 'output' / name
                    if path.is_file():
                        pins[name] = dict(bytes=path.stat().st_size, sha256=sha(path))
                        assert task.upload_artifact(f'unit{unit}-{name}', path, wait_on_upload=True)
                assert code == 0 and set(pins) == set(names)
                receipt = dict(unit=unit, exit_code=code, gpu_uuid=assignment[unit], input_sha256=spec['sha256'],
                               runner_sha256=spec['runner_sha256'], artifacts=pins)
                proof = slot/'slot-terminal.json'
                proof.write_text(json.dumps(receipt, sort_keys=True))
                assert task.upload_artifact(f'unit{unit}-slot-terminal', proof, wait_on_upload=True)
            except Exception as error:
                errors[unit] = type(error).__name__
    if errors:
        raise RuntimeError(f'Slot or artifact registration failures {errors}')
