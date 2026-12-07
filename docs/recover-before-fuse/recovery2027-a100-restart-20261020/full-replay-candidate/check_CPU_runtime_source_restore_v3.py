"""Actual frozen-source restore/reuse and refusal controls; no model execution."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile

from preflight_CPU_runtime import restore_sources

HERE=Path(__file__).resolve().parent


def main():
    package=HERE/'cpu-reader-source-package-v3-20261021'
    raw=(package/'sources.tar.gz').read_bytes()
    manifest=json.loads((package/'manifest.json').read_text())
    checks={}
    with tempfile.TemporaryDirectory(dir='/private/tmp') as temporary:
        root=Path(temporary)
        first=restore_sources(raw,manifest,root)
        assert restore_sources(raw,manifest,root)==first and first['files']==39
        checks['actual_39_source_members_restore_and_identical_reuse']=True
        target=root/manifest['files'][0]['original_path'].lstrip('/')
        target.write_bytes(b'preserved differing bytes')
        try:restore_sources(raw,manifest,root)
        except AssertionError:pass
        else:raise AssertionError('Differing source accepted')
        assert target.read_bytes()==b'preserved differing bytes'
        checks['differing_existing_source_preserved_and_rejected']=True
    for label,change in (
        ('archive_byte_corruption',lambda m:m.update(archive_sha256='0'*64)),
        ('outside_namespace',lambda m:m['files'][0].update(original_path='/etc/forbidden-runtime-control')),
    ):
        candidate=copy.deepcopy(manifest);change(candidate)
        with tempfile.TemporaryDirectory(dir='/private/tmp') as temporary:
            root=Path(temporary)
            try:restore_sources(raw,candidate,root)
            except AssertionError:pass
            else:raise AssertionError(label)
            assert not list(root.iterdir())
        checks[label]=True
    report=dict(passed=True,checks=checks,preflight_sha256=hashlib.sha256((HERE/'preflight_CPU_runtime.py').read_bytes()).hexdigest(),
                test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                actual_source_archive_sha256=hashlib.sha256(raw).hexdigest(),source_files_restored=39,
                remote_runtime_executed=False,real_model_or_output_checks=0,scientific_acceptance=False)
    (HERE/'CPU-runtime-source-restore-v3-controls.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
