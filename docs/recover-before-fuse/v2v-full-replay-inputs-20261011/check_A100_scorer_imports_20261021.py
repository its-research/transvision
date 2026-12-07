"""Sealed-source import control only; no cache, model or numerical execution."""
import ast
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    # Existing local dependencies are used only for this source import control.
    sys.path.append('/Users/lbin/.local/share/recover-before-fuse/calibration-venv/lib/python3.12/site-packages')
    package = json.loads((HERE / 'A100-scorer-payload-v3-20261021.json').read_text())
    plan = json.loads(Path(package['plan']).read_text())
    assert hashlib.sha256(Path(package['plan']).read_bytes()).hexdigest() == package['plan_sha256']
    archive = package['source_metadata_archive']
    assert hashlib.sha256(Path(archive['path']).read_bytes()).hexdigest() == archive['sha256']
    loaded = {}; imports = set()
    with tempfile.TemporaryDirectory(prefix='rbf-scorer-import-control-') as directory:
        root = Path(directory)
        with tarfile.open(archive['path'], 'r|gz') as stream:
            for member in stream:
                if not member.name.startswith('source/'):
                    continue
                assert member.isfile() and '..' not in Path(member.name).parts
                raw = stream.extractfile(member).read()
                assert hashlib.sha256(raw).hexdigest() == plan['payload_members'][member.name]['sha256']
                destination = root / member.name
                destination.parent.mkdir(parents=True, exist_ok=True); destination.write_bytes(raw)
                for node in ast.walk(ast.parse(raw)):
                    if isinstance(node, ast.Import):
                        imports.update(n.name.split('.')[0] for n in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        imports.add(node.module.split('.')[0])
        sys.path.insert(0, str(root / 'source'))
        modules = ['paper_native_cache', 'paper_nominal_admission', 'paper_evaluation_policy',
                   'forest_cache_stream', 'forest_tracking', 'forest_row_context',
                   'forest_training_checkpoint', 'forest_training_data', 'forest_training']
        for name in modules:
            module = importlib.import_module('transvision.models.event_track_v2x.' + name)
            path = Path(module.__file__)
            assert path.is_relative_to(root / 'source')
            member = str(path.relative_to(root))
            pin = hashlib.sha256(path.read_bytes()).hexdigest()
            assert pin == plan['payload_members'][member]['sha256']
            loaded[name] = pin
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'scipy', 'cryptography', 'cffi', 'pycparser')}
    assert versions['cryptography'] == '46.0.3'
    report = dict(source_import_control_passed=True, imported_modules=loaded,
                  inspected_absolute_import_roots=sorted(imports), local_control_versions=versions,
                  sealed_plan_sha256=package['plan_sha256'],
                  candidate_pip_requirements='clearml==2.1.2\nnumpy==1.26.4\nscipy==1.14.1\ncryptography==46.0.3\ncffi==2.1.1\npycparser==3.0',
                  actual_Linux_candidate_environment_tested=False,
                  model_constructed=False, actual_GPU_or_CPU_model_execution=False,
                  retry_submitted=False, scientific_acceptance=False)
    (HERE / 'A100-cache-scorer-dependency-import-control-20261021.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
