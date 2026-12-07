"""Refresh only the host-admission bootstrap; preserve the published payload bytes."""
from pathlib import Path
import hashlib
import json
import shutil

P = Path(__file__).resolve().parent
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    package = P / 'optimized-source-overlay.tar'
    assert sha(package) == 'b951174d097f987d870bff55a8cc6f5938a9ea5052477b7a2b6fd6c29e7d0014'
    record = P / 'bootstrap-materialization.json'; value = json.loads(record.read_bytes())
    old = P / 'teacher3090_optimized_bootstrap.py'
    assert sha(old) == value['bootstrap']['sha256']
    target = P / ('preserved-bootstrap-' + sha(old)[:12]); target.mkdir(exist_ok=False)
    for path in (old, record, P / 'bootstrap-software-controls.json'):
        if path.exists():
            shutil.copyfile(path, target / path.name)
            assert sha(path) == sha(target / path.name)
    source = (P / 'teacher3090_optimized_bootstrap.template.py').read_text().replace('__PINNED_RELEASE__', repr(value['pins']))
    assert source != old.read_text(); compile(source, str(old), 'exec')
    old.write_text(source)
    value['bootstrap'] = dict(path=str(old), bytes=old.stat().st_size, sha256=sha(old))
    value['physical_identity_correction'] = dict(
        qualification_basis='whole_host_inventory_index_uuid', remaining45_basis='device_minor',
        inventory_index_assumed_equal_to_device_minor=False,
        prior_bootstrap_sha256=sha(target / old.name), overlay_bytes_unchanged=True)
    record.write_text(json.dumps(value, indent=2) + '\n')
    controls = P / 'bootstrap-software-controls.json'
    if controls.exists():
        controls.rename(target / 'controls-before-recheck.json')
    print(json.dumps(dict(bootstrap=value['bootstrap'], overlay=value['overlay'], preserved=str(target))))


if __name__ == '__main__':main()
