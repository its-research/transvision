"""Reviewable tail appended to the frozen admission prefix by the local builder."""

def download_original_failed_archive(original, root, contract):
    source = Task.get_task(task_id=contract['source_task'])
    source.reload()
    require(str(source.status) == 'failed', 'source task terminal changed')
    artifact = source.artifacts['failed-partial-unit']
    pin = contract['failed_archive']
    require(artifact.size == pin['bytes'] and artifact.hash == pin['sha256'], 'registered failed archive differs')
    from urllib.parse import urlsplit
    u = urlsplit(artifact.url)
    require(u.scheme == 'http' and u.hostname == '10.100.34.118' and u.port == 8081, 'archive host differs')
    target = root / 'original-failed-partial.tar.gz'
    h = hashlib.sha256(); count = 0
    with requests.get(artifact.url, headers=Session().add_auth_headers({'Accept-Encoding':'identity'}),
                      stream=True, allow_redirects=False, timeout=(15,120)) as response:
        response.raise_for_status(); response.raw.decode_content = False
        with target.open('xb') as stream:
            for block in iter(lambda:response.raw.read(1048576), b''):
                stream.write(block); h.update(block); count += len(block)
    require(count == pin['bytes'] and h.hexdigest() == pin['sha256'], 'failed archive full readback differs')
    destination = root / 'original-failed-partial'
    original.extract(target, destination)
    database = destination / pin['member']
    verify(database, contract['original_database'])
    require(database_head(database) == contract['original_database_head'], 'failed archive DB head differs')
    write(root / 'failed-source-readback.json', dict(task=source.id, url=artifact.url,
          archive=dict(bytes=count, sha256=h.hexdigest()), database=record(database),
          original_failed_task_modified=False))
    return database


def publish_diagnostic_result(task, root, contract, output):
    """Retain a changed copy; reference original bytes only when exactly equal."""
    layout = {'archived':{}, 'identical_original_references':{}}
    members = []
    if output.exists():
        for path in sorted(output.rglob('*')):
            if not path.is_file():
                continue
            name = str(path.relative_to(output))
            pin = record(path)
            if name == 'diagnostic-copy.sqlite' and pin == contract['original_database']:
                layout['identical_original_references'][name] = dict(pin, source_task=contract['source_task'],
                    source_artifact=contract['failed_archive']['artifact'], source_member=contract['failed_archive']['member'])
            else:
                layout['archived']['output/' + name] = pin
                members.append((path, 'output/' + name))
    for name in ('diagnostic-entry-terminal.json', 'failed-source-readback.json', 'single-transaction.log'):
        path = root / name
        if path.is_file():
            layout['archived'][name] = record(path); members.append((path,name))
    terminal_path = output / 'terminal.json'
    layout['original_database_preserved'] = (json.loads(terminal_path.read_bytes()).get(
        'original_source_and_database_unchanged') if terminal_path.exists() else None)
    layout['source_database_never_opened_for_write_by_entry'] = True
    write(root / 'artifact-layout.json', layout)
    archive = root / 'single-transaction-diagnostic.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for path, name in members:
            tar.add(path, arcname=name, recursive=False)
        tar.add(root / 'artifact-layout.json', arcname='artifact-layout.json', recursive=False)
    task.upload_artifact('single-transaction-diagnostic', artifact_object=str(archive), wait_on_upload=True)
    task.reload()
    artifact = task.artifacts['single-transaction-diagnostic']
    require(artifact.hash == sha(archive) and artifact.size == archive.stat().st_size,
            'diagnostic artifact registration differs')


def main():
    import argparse, datetime, importlib.util, time
    parser = argparse.ArgumentParser()
    for name in ('contract-sha256','authorization'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    package = Path(__file__).resolve().parent
    contract_path = package / 'single-event-contract.json'
    require(sha(contract_path) == args.contract_sha256, 'contract differs')
    contract = json.loads(contract_path.read_bytes())
    grant = json.loads(Path(args.authorization).read_bytes())
    verify_authorization(grant, args.contract_sha256)
    origin = package / 'unit5-qualified-output-prefilter-bootstrap.py'
    verify(origin, contract['original_bootstrap'])
    spec = importlib.util.spec_from_file_location('source_bound_original_bootstrap', origin)
    original = importlib.util.module_from_spec(spec); spec.loader.exec_module(original)
    # Only PLAN and the original safe-extract helper are used. original.main is never called.
    globals()['PLAN'] = original.PLAN
    globals()['extract'] = original.extract
    task = Task.init()
    root = Path(tempfile.mkdtemp(prefix='rbf-unit5-single-transaction-'))
    output = root / 'diagnostic-output'
    started = time.perf_counter()
    terminal = {'status':'entry_failed', 'contract_sha256':args.contract_sha256,
                'started_at':datetime.datetime.now().astimezone().isoformat(),
                'single_event_only':True, 'automatic_retry':False, 'full81_accepted':False}
    try:
        manifest = admit_original_environment(task, root)
        verify(manifest, contract['actual_runtime_manifest'])
        source_database = download_original_failed_archive(original, root, contract)
        cmd = [sys.executable, '-I', str(package/'run_single_event.py'), '--runtime', str(root/'runtime'),
            '--runtime-manifest', str(manifest), '--inputs', str(root/'seed1337'), '--database', str(source_database),
            '--contract', str(contract_path), '--contract-sha256', args.contract_sha256,
            '--authorization', str(Path(args.authorization).resolve()), '--output', str(output),
            '--attempt-marker', str(root/'single-transaction-attempt-once.json'),
            '--execute-one-authorized-transaction']
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        with (root/'single-transaction.log').open('x') as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            while child.poll() is None:
                try:
                    stat = Path(f'/proc/{child.pid}/stat').read_text().split(') ',1)[1].split()
                    cpu = (int(stat[11])+int(stat[12]))/os.sysconf('SC_CLK_TCK')
                except FileNotFoundError:
                    cpu = None
                trace = output/'capacity-trace.jsonl'
                print(json.dumps(dict(phase='single_transaction_diagnostic_running', event_ordinal=272,
                    attempt_wall_seconds=time.perf_counter()-started, process_CPU_seconds=cpu,
                    trace_bytes=trace.stat().st_size if trace.exists() else 0,
                    CPU_is_not_proof_of_progress=True)), flush=True)
                time.sleep(30)
        terminal.update(status='diagnostic_child_finished', child_returncode=child.returncode)
        require(child.returncode == 0, 'single diagnostic did not produce the expected measured exception; preserve, no retry')
    except BaseException as error:
        terminal.update(status='entry_failed', error_type=type(error).__name__, error=str(error),
                        traceback=__import__('traceback').format_exc())
        raise
    finally:
        terminal.update(finished_at=datetime.datetime.now().astimezone().isoformat(),
                        entry_wall_seconds=time.perf_counter()-started)
        write(root/'diagnostic-entry-terminal.json', terminal)
        publish_diagnostic_result(task, root, contract, output)


if __name__ == '__main__':
    main()
