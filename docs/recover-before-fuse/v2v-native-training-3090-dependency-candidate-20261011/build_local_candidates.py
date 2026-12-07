"""Repackage qualified inputs locally with two frozen lazy dependencies only."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
TRANSPORT = ROOT.parent/'v2v-native-training-3090-transport-candidate-20261011'
OUTPUT = Path('/private/tmp/rbf-native-dependency-repair-20261011')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert not OUTPUT.exists(), 'Preserve existing candidate outputs'
    OUTPUT.mkdir()
    diagnosis = json.loads((ROOT/'dependency-diagnosis.json').read_bytes())
    assert diagnosis['row_protocol_matches_original_manifest']
    additions = {name:(ROOT/'source'/name).read_bytes() for name in diagnosis['added_dependencies']}
    for name, raw in additions.items():
        assert hashlib.sha256(raw).hexdigest() == diagnosis['added_dependencies'][name]['sha256']
    jobs = json.loads((TRANSPORT/'candidate-recipes.json').read_bytes())['jobs']
    results = []
    for job in jobs:
        original = job['recipe']['input_bundle']
        path = Path('/private/tmp/rbf-3090-native-input-route-readback')/(original['sha256']+'.partial')
        assert path.stat().st_size == original['bytes'] and sha(path) == original['sha256']
        target = OUTPUT/f'seed{job["seed"]}-input-bundle.tar.gz'
        with tarfile.open(path) as source:
            members = source.getmembers()
            assert len({m.name for m in members}) == len(members)
            plan = json.load(source.extractfile('bundle-plan.json'))
            closure = json.load(source.extractfile('training-source-closure.json'))
            old_semantic = json.loads(json.dumps(plan['semantic']))
            for name, raw in additions.items():
                assert name not in plan['semantic']['source_sha256']
                plan['semantic']['source_sha256'][name] = hashlib.sha256(raw).hexdigest()
            closure.update(kind='native_v2_top_level_and_config_lazy_import_source_closure',
                           files=sorted(plan['semantic']['source_sha256']), source_sha256=plan['semantic']['source_sha256'],
                           original_closure_sha256=old_semantic['source_closure_sha256'],
                           configuration_lazy_import_verified=True, full_GPU_training_qualified=False)
            closure_bytes = canonical(closure)+b'\n'
            plan['semantic']['source_closure_sha256'] = hashlib.sha256(closure_bytes).hexdigest()
            plan['semantic_training_identity'] = hashlib.sha256(canonical(plan['semantic'])).hexdigest()
            changed = {'bundle-plan.json':canonical(plan)+b'\n', 'training-source-closure.json':closure_bytes}
            for name, raw in additions.items():
                changed['source/'+name] = raw
            same = {k:v for k,v in plan['semantic'].items() if k not in ('source_sha256','source_closure_sha256')}
            assert same == {k:v for k,v in old_semantic.items() if k not in ('source_sha256','source_closure_sha256')}
            unchanged = {}
            with tarfile.open(target, 'x:gz', compresslevel=1) as output:
                for member in members:
                    assert member.isfile() or member.isdir()
                    assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
                    if member.name in changed:
                        continue
                    if member.isdir():
                        output.addfile(member)
                        continue
                    raw = source.extractfile(member).read()
                    unchanged[member.name] = hashlib.sha256(raw).hexdigest()
                    output.addfile(member, io.BytesIO(raw))
                for name, raw in sorted(changed.items()):
                    member = tarfile.TarInfo(name)
                    member.size, member.mode = len(raw), 0o644
                    output.addfile(member, io.BytesIO(raw))
        with tarfile.open(target) as readback:
            files = {m.name:m for m in readback.getmembers() if m.isfile()}
            assert set(files) == set(unchanged)|set(changed)
            for name, expected in unchanged.items():
                assert hashlib.sha256(readback.extractfile(name).read()).hexdigest() == expected
            for name, expected in changed.items():
                assert readback.extractfile(name).read() == expected
        row = dict(seed=job['seed'], original_input=original, candidate_path=str(target),
                   candidate_sha256=sha(target), candidate_bytes=target.stat().st_size,
                   bundle_plan_sha256=hashlib.sha256(changed['bundle-plan.json']).hexdigest(),
                   semantic_training_identity=plan['semantic_training_identity'],
                   original_27_source_files_and_all_data_members_byte_identical=True,
                   unchanged_members=unchanged, modified_metadata=sorted(set(changed)-{'source/'+n for n in additions}),
                   added_source_files=diagnosis['added_dependencies'], cloud_published=False,
                   GPU_training_qualified=False, scientific_acceptance=False)
        results.append(row)
        print(json.dumps({k:row[k] for k in ('seed','candidate_path','candidate_sha256','candidate_bytes')}), flush=True)
    (ROOT/'local-candidate-packages.json').write_text(json.dumps(dict(jobs=results, scope='local byte-preserving dependency candidates only', new_retry_authorization_pending=True), indent=2)+'\n')


if __name__ == '__main__':
    main()
