"""Prepared single unit9 independent Task. Explicit scientific grant required."""
from pathlib import Path
import hashlib, json, tarfile, importlib.util, datetime, sys, traceback
from clearml import Task
from clearml.backend_api.session import Session
import requests
ROOT = Path('/home/lbin/rbf-V2V-unit9-static-candidate-preparation-20261109/bound-helper-candidate')
BASE = Path('/Volumes/Data/test/recover-before-fuse')
PACKAGE_SHA = '8bcf47657718e3d323146e8694acef6724e7c215c46bd86b4696caec2e1ae60d'
PIPELINE_SHA = '2ad0d2fd7d04f1304cf2ff5d993c6b5af328dc52f55ddd3c814b67fa4a67f7e4'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''):
            h.update(b)
    return h.hexdigest()

def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')

def effective_available_memory(mem_available, maximum, current):
    assert type(mem_available) is int and mem_available >= 0
    if maximum == 'max':
        return mem_available
    assert int(maximum) >= 0 and int(current) >= 0
    return min(mem_available, max(0, int(maximum) - int(current)))

def main():
    task = Task.init()
    params = task.get_parameters()
    grant = json.loads(params['General/scientific_grant_json'])
    sub = json.loads(params['General/producer_submission_json'])
    assert grant['approved'] is True and grant['explicit_user_reply']
    assert grant['independent_entry_SHA256'] == hashlib.sha256(task.data.script.diff.encode()).hexdigest()
    assert grant['scope'] == 'V2V-unit9-first-production-and-six-checks-once' and grant['automatic_retry'] is False
    assert grant['producer_task_id'] == sub['task_id'] and grant['package_SHA256'] == PACKAGE_SHA
    assert not ROOT.exists() and (not any((p.is_symlink() for p in ROOT.parents)))
    ROOT.mkdir(parents=True)
    out = BASE / ('unit9-independent-' + task.id)
    state = dict(task_id=task.id, producer_task_id=sub['task_id'], started=datetime.datetime.now(datetime.timezone.utc).isoformat(), automatic_retry=False, full81_accepted=False)
    try:
        pub = Task.get_task(task_id=params['General/package_publication_task'])
        assert str(pub.status) == 'completed'
        a = pub.artifacts['unit9-pipeline-package']
        assert a.hash == PACKAGE_SHA and a.size == 11386880 and a.url.startswith('http://10.100.34.118:8081/')
        archive = ROOT / 'approved-package.tar'
        h = hashlib.sha256()
        count = 0
        with requests.get(a.url, headers=Session().add_auth_headers({'Accept-Encoding': 'identity'}), stream=True, allow_redirects=False, timeout=(15, 120)) as response:
            response.raise_for_status()
            response.raw.decode_content = False
            with archive.open('xb') as f:
                for b in iter(lambda: response.raw.read(1048576), b''):
                    count += len(b)
                    assert count <= 11386880
                    h.update(b)
                    f.write(b)
        assert count == 11386880 and h.hexdigest() == PACKAGE_SHA
        seen = set()
        with tarfile.open(archive) as tar:
            for m in tar:
                assert m.isfile() and Path(m.name).name == m.name and (m.name not in seen)
                seen.add(m.name)
                with (ROOT / m.name).open('xb') as f:
                    f.write(tar.extractfile(m).read())
        assert len(seen) == 11
        entry = ROOT / 'complete_unit9_pipeline_source_guarded_candidate.py'
        assert sha(entry) == PIPELINE_SHA
        grantfile = ROOT / 'actual-scientific-grant.json'
        save(grantfile, grant)
        subfile = ROOT / 'actual-producer-submission.json'
        save(subfile, sub)
        spec = importlib.util.spec_from_file_location('unit9_complete_supervisor', entry)
        supervisor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(supervisor)
        mem = int(next((v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))) * 1024
        cg = Path('/sys/fs/cgroup')
        maximum = (cg / 'memory.max').read_text().strip()
        current = (cg / 'memory.current').read_text().strip()
        assert effective_available_memory(mem, maximum, current) > 8 * 1024 ** 3, 'Original effective memory floor not met'
        saved = sys.argv[:]
        try:
            sys.argv = [str(entry), '--grant', str(grantfile), '--grant-SHA256', sha(grantfile), '--submission', str(subfile), '--output', str(out)]
            supervisor.main()
        finally:
            sys.argv = saved
        final = out / 'unit9-complete.json'
        assert final.is_file()
        state.update(original_six_checks_and_terminal_SHA_passed=True, receipt_SHA256=sha(final))
    except BaseException:
        state['failure'] = traceback.format_exc()
        raise
    finally:
        state['finished'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        terminal = ROOT / 'independent-API-terminal.json'
        save(terminal, state)
        assert task.upload_artifact('unit9-independent-terminal', artifact_object=str(terminal), wait_on_upload=True, retries=0, delete_after_upload=False)
        inventory = []
        if out.exists():
            for file in sorted(out.rglob('*')):
                assert not file.is_symlink()
                if file.is_file():
                    relative = str(file.relative_to(out))
                    row = dict(path=relative, bytes=file.stat().st_size, sha256=sha(file), retained_native_path=str(file))
                    inventory.append(row)
                    if row['bytes'] <= 2 * 1024 ** 2:
                        key = 'unit9-' + relative.replace('/', '--')
                        assert task.upload_artifact(key, artifact_object=str(file), wait_on_upload=True, retries=0, delete_after_upload=False)
        index = ROOT / 'native-output-full-SHA-inventory.json'
        save(index, dict(files=inventory, original_payloads_preserved=True, automatic_retry=False))
        assert task.upload_artifact('unit9-native-full-SHA-inventory', artifact_object=str(index), wait_on_upload=True, retries=0, delete_after_upload=False)
        print(json.dumps(state), flush=True)
if __name__ == '__main__':
    main()
