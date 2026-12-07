"""Prepare another frozen seed official-test cache transport without dispatch.

Every original manifest member is read and hashed. No input values, model,
schedule, tracker configuration, or scientific acceptance are changed.
"""
import argparse
import datetime
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
EVIDENCE=Path('/Volumes/Data/test/recover-before-fuse')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,choices=(1337,3407),required=True)
    seed=parser.parse_args().seed
    composition=HERE/'bound-run-composition-20261021/composed-runs.json'
    runs=json.loads(composition.read_text())
    cases=[r for r in runs['runs'] if r['seed']==seed and r['split']=='official_test']
    assert len(cases)==3 and len({r['cache_manifest']['sha256'] for r in cases})==1
    qualification_path=HERE.parent/'v2v-native-training-3090-dependency-candidate-20261011'/f'seed{seed}-checkpoint-independent-qualification.json'
    qualification=json.loads(qualification_path.read_text())
    assert qualification['seed']==seed and qualification['registered_bytes_and_full_forward_accepted'] is True
    assert qualification['atol']==qualification['rtol']==1e-4
    for case in cases:
        assert case['checkpoint_task']==qualification['task_id']
        assert case['checkpoint']['sha256']==qualification['checkpoint_sha256']==sha(case['checkpoint']['path'])
        checkpoint=json.loads(Path(case['checkpoint']['path']).read_text())
        assert checkpoint['seed']==seed and checkpoint['dataset']=='v2v4real'
        assert checkpoint['weights']['sha256']==qualification['weights_sha256']
        for name in ('configuration','schedule','nominal_admission'):
            assert sha(case[name]['path'])==case[name]['sha256']
    record=cases[0]['cache_manifest'];manifest_path=Path(record['path']);root=manifest_path.parent
    assert sha(manifest_path)==record['sha256']
    manifest=json.loads(manifest_path.read_text())
    assert manifest['dataset']=='v2v4real' and manifest['split']=='official_test' and manifest['gt_in_cache'] is False
    assert manifest['fixture'] is False and len(manifest['sequences'])==9 and manifest['frame_count']==3986
    rows=[dict(member='cache/manifest.json',bytes=manifest_path.stat().st_size,sha256=record['sha256'])]
    for frame in manifest['frames']:
        for kind in ('metadata','arrays'):
            value=frame[kind];name=value['path'];relative=Path(name)
            assert not relative.is_absolute() and len(relative.parts)==1
            rows.append(dict(member='cache/'+name,bytes=value['bytes'],sha256=value['sha256']))
    assert len(rows)==7973 and len({r['member'] for r in rows})==len(rows)
    assert {r['member'][6:] for r in rows}=={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    assert not any(p.is_symlink() for p in (root,*root.parents))
    output=EVIDENCE/f'v2v{seed}-A100-scorer-cache-20261021'
    assert not output.exists();output.mkdir()
    archive=output/'official-test-cache.tar.gz'
    with tarfile.open(archive,'x:gz',compresslevel=1) as target:
        for row in rows:
            path=root/row['member'][6:]
            assert not path.is_symlink() and path.stat().st_size==row['bytes'] and sha(path)==row['sha256']
            info=tarfile.TarInfo(row['member']);info.size=row['bytes'];info.mtime=0;info.mode=0o644
            with path.open('rb') as source:target.addfile(info,source)
    expected={r['member']:r for r in rows};seen=set()
    with tarfile.open(archive,'r|gz') as source:
        for member in source:
            assert member.isfile() and member.name not in seen and member.name in expected
            row=expected[member.name];assert member.size==row['bytes']
            h=hashlib.sha256();size=0
            with source.extractfile(member) as stream:
                for data in iter(lambda:stream.read(1024**2),b''):size+=len(data);h.update(data)
            assert size==row['bytes'] and h.hexdigest()==row['sha256'];seen.add(member.name)
    assert seen==set(expected) and sha(manifest_path)==record['sha256']
    report=dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=seed,split='official_test',
        cache_manifest=record,sequences=manifest['sequences'],source_frames=3986,source_detections=manifest['detection_count'],
        members=rows,archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),
        uncompressed_file_bytes=sum(r['bytes'] for r in rows),all_original_and_archive_member_bytes_verified=True,
        builder_sha256=sha(Path(__file__)),composition_sha256=sha(composition),
        checkpoint_qualification=dict(path=str(qualification_path),sha256=sha(qualification_path)),
        checkpoint_sha256=qualification['checkpoint_sha256'],weights_sha256=qualification['weights_sha256'],
        remote_dispatched=False,
        arrays_numerically_recomputed=False,model_loaded=False,CUDA_or_branch_state_executed=False,
        scientific_acceptance=False)
    with (output/'package.json').open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    local=HERE/f'A100-scorer-cache-package-seed{seed}-20261021.json'
    assert not local.exists()
    local.write_text(json.dumps(dict(package=str(output/'package.json'),package_sha256=sha(output/'package.json'),
        archive=report['archive'],members=len(rows),sequences=9,all_member_bytes_verified=True,
        numerical_or_runtime_acceptance=False,scientific_acceptance=False),indent=2)+'\n')
    print(local.read_text())


if __name__=='__main__':main()
