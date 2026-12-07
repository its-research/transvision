"""Stage the native V2V measurement runner with the frozen scorer and revised CI."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

from audit_native_baseline_inputs import REPO, ROOT
from collect_native_clearml import OUT
from read_native_metric_receipt import digest


def verified_archive(proof):
    path = Path(proof['archive'])
    assert digest(path) == proof['archive_sha256']
    return tarfile.open(path)


def main():
    entry_proof = ROOT/'native-resource-measurement-entry-control.json'
    entry = json.loads(entry_proof.read_bytes())
    model_proof = ROOT/'native-resource-train-model-package.json'
    model = json.loads(model_proof.read_bytes())
    assert digest(model_proof) == entry['model_package_sha256']
    root_files = ('transvision/__init__.py', 'transvision/version.py', 'transvision/register.py',
                  'transvision/models/__init__.py')
    module = REPO/'transvision/models/event_track_v2x'
    tools = ('__init__.py', 'scan_paper_resources.py', 'persistent_mht_tracking.py',
             'ranked_partial_assignment.py', 'run_paper.py', 'evaluate_paper.py', 'rbf_gpu_replay_measurement.py')
    files = {name: (REPO/name).read_bytes() for name in root_files}
    files.update({p.relative_to(REPO).as_posix(): p.read_bytes() for p in module.glob('*.py')})
    files.update({f'tools/event_track_v2x/{name}': (REPO/'tools/event_track_v2x'/name).read_bytes() for name in tools})
    files.update({name: (ROOT/name).read_bytes() for name in ('plan_native_resource_measurement.py', 'read_native_metric_receipt.py')})
    with verified_archive(model) as archive:
        sources = {p: sha for p, sha in model['members'].items() if p.startswith('transvision/')}
        assert len(sources) == 7
        for name, expected in sources.items():
            raw = archive.extractfile(name).read()
            assert hashlib.sha256(raw).hexdigest() == expected
            files[name] = raw
    prior = json.loads((ROOT/'native-m1-training-current.json').read_bytes())['identity_based_baselines']['packaged_inputs']
    assert prior['verified_from_clearml'] and prior['sha256'] == entry['reference_package_sha256']
    with verified_archive(dict(archive=OUT/prior['file'], archive_sha256=prior['sha256'])) as archive:
        files['v2v-ci-source.py'] = archive.extractfile('v2v-ci-source.py').read()
    pins = {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}
    assert {pins['v2v-ci-source.py']} == {r['ci_reference_sha256'] for r in entry['by_delay_us'].values()}
    assert pins['tools/event_track_v2x/scan_paper_resources.py'] == entry['plan_source_sha256']
    assert pins['transvision/models/event_track_v2x/paper_v2v_ci_reference.py'] == entry['ci_adapter_sha256']
    for name, raw in files.items():
        compile(raw, name, 'exec')
    archive = OUT/f'native-v2v-resource-measurement-code-{digest(entry_proof)[:12]}.tar.gz'
    temporary = archive.with_suffix('.partial')
    with tarfile.open(temporary, 'w:gz', compresslevel=3) as target:
        for name, raw in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            target.addfile(member, io.BytesIO(raw))
    with tarfile.open(temporary, 'r:gz') as source:
        assert len(source.getnames()) == len(pins) and set(source.getnames()) == pins.keys()
        for member in source:
            assert member.isfile()
            with source.extractfile(member) as content:
                assert hashlib.file_digest(content, 'sha256').hexdigest() == pins[member.name]
    temporary.replace(archive)
    output = ROOT/'native-resource-measurement-code-package.json'
    proof = dict(kind='v2v_native_resource_measurement_code_package_v1', archive=str(archive),
                 archive_sha256=digest(archive), archive_bytes=archive.stat().st_size, members=pins,
                 entry_control_sha256=digest(entry_proof), frozen_scorer_members=sources,
                 ci_reference_sha256=pins['v2v-ci-source.py'], target_runtime_executed=False)
    pending = output.with_suffix('.partial')
    pending.write_text(json.dumps(proof, indent=2)+'\n')
    pending.replace(output)
    print(output, archive.stat().st_size, flush=True)


if __name__ == '__main__':
    main()
