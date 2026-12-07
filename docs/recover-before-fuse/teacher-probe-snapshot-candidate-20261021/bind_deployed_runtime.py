"""Read-only reconstruction of the frozen teacher sources; never imports them."""
import ast
import base64
import hashlib
import json
import tarfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEPLOYED = ROOT / 'teacher-authorized-restart-20261011/four-A100-compact-20261020'
BOOTSTRAP = DEPLOYED / 'teacher3407-four-A100-compact-candidate.py'
EXPECTED_BOOTSTRAP = 'da299e0c8ed690fc36e5edfa93675e89d3811f457ee66bb4478d1fa100aba68b'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_exact(path, raw):
    if path.exists():
        assert path.read_bytes() == raw, f'existing content differs: {path}'
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as out:
            out.write(raw)


def main():
    plan = json.loads((DEPLOYED / 'plan-candidate.json').read_text())
    bootstrap = BOOTSTRAP.read_bytes()
    assert digest(bootstrap) == EXPECTED_BOOTSTRAP
    definitions = {}
    for node in ast.parse(bootstrap).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ('PATCHES', 'REPLACEMENTS'):
                definitions[target.id] = ast.literal_eval(node.value)
    patches, replacements = definitions['PATCHES'], definitions['REPLACEMENTS']
    assert plan['exclusive_patches'] == {k: v['sha256'] for k, v in patches.items()}
    assert plan['source_replacements'] == {
        k: {f: v[f] for f in ('before_sha256', 'sha256')} for k, v in replacements.items()
    }
    spec = plan['source']
    archive = HERE / 'registered-original-source.tar.gz'
    if not archive.exists():
        from clearml import Task
        from clearml.backend_api.session import Session
        import requests
        task = Task.get_task(task_id=spec['task'])
        assert str(task.status) == 'completed'
        artifact = task.artifacts[spec['key']]
        assert artifact.hash == spec['sha256'] and artifact.size == spec['bytes']
        url = urlsplit(artifact.url)
        assert url.scheme == 'http' and url.netloc in ('10.100.34.118:8081', '10.100.35.118:8081')
        url = url._replace(netloc='10.100.34.118:8081').geturl()
        headers = Session().add_auth_headers({'Accept-Encoding': 'identity'})
        with requests.get(url, headers=headers, stream=True, allow_redirects=False,
                          timeout=(15, 120)) as response:
            response.raise_for_status()
            assert response.status_code == 200
            assert response.headers.get('Content-Encoding', 'identity').lower() == 'identity'
            raw = response.raw.read(spec['bytes'] + 1, decode_content=False)
        assert len(raw) == spec['bytes'] and digest(raw) == spec['sha256']
        write_exact(archive, raw)
    raw = archive.read_bytes()
    assert len(raw) == spec['bytes'] and digest(raw) == spec['sha256']
    members = {}
    with tarfile.open(archive) as bundle:
        names = set()
        for member in bundle.getmembers():
            path = Path(member.name)
            assert not path.is_absolute() and '..' not in path.parts
            assert member.isfile() or member.isdir()
            assert member.name not in names
            names.add(member.name)
            if member.isfile():
                members[member.name] = bundle.extractfile(member).read()
    manifest = json.loads(members['source-manifest.json'])
    assert manifest['bootstrap_sha256'] == plan['parent_bootstrap_sha256']
    for row in manifest['files']:
        assert digest(members[row['path']]) == row['sha256'], row['path']
    original = dict(members)
    for name, item in patches.items():
        assert name not in original
        raw = zlib.decompress(base64.b64decode(item['data']))
        assert digest(raw) == item['sha256']
        original[name] = raw
    for name, item in replacements.items():
        assert digest(original[name]) == item['before_sha256']
        raw = zlib.decompress(base64.b64decode(item['data']))
        assert digest(raw) == item['sha256']
        original[name] = raw
    candidate = dict(original)
    target = 'transvision/models/event_track_v2x/exclusive_teacher_probe_witness.py'
    binding = json.loads((HERE / 'source-binding.json').read_text())
    assert digest(original[target]) == binding['original_source_sha256']
    candidate[target] = (HERE / 'exclusive_teacher_probe_witness.py').read_bytes()
    assert digest(candidate[target]) == binding['candidate_sha256']
    for path, expected in binding['source_dependencies'].items():
        relative = str(Path(path).relative_to(ROOT.parent.parent))
        assert digest(original[relative]) == expected, relative
    differences = [name for name in original if original[name] != candidate[name]]
    assert differences == [target]
    rows = []
    for name in sorted(original):
        write_exact(HERE / 'runtime-original' / name, original[name])
        write_exact(HERE / 'runtime-candidate' / name, candidate[name])
        rows.append({'path': name, 'original_sha256': digest(original[name]),
                     'candidate_sha256': digest(candidate[name]), 'bytes': len(original[name])})
    report = {
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'source_archive': spec, 'bootstrap_sha256': EXPECTED_BOOTSTRAP,
        'base_manifest_files_verified': len(manifest['files']),
        'patches_verified': len(patches), 'replacements_verified': len(replacements),
        'files': rows, 'candidate_changed_files': differences,
        'complete_bootstrap_source_tree_reconstructed': True,
        'runtime_dependencies_or_external_assets_qualified': False,
        'runtime_import_executed': False, 'scientific_computation_executed': False,
        'real_event_parity_passed': False, 'teacher_modified': False,
        'deployment_ready': False,
    }
    (HERE / 'full-runtime-source-binding.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()
