"""Package qualified input metadata; reuse the original registered raw cache.

No inference, replay or numerical acceptance is performed. Payloads stay on
the external disk, and all historical input/transport failures are preserved.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent
EVIDENCE=Path('/Volumes/Data/test/recover-before-fuse')
INPUT_MANIFEST=HERE.parents[1]/'seed2027-rerun-acceptance-20261008/semantic-input-bundle-manifest-20261019.json'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(1024**2),b''):h.update(data)
    return h.hexdigest()


def build(output):
    output=Path(output).absolute()
    assert output.is_relative_to(EVIDENCE) and not output.exists()
    assert not any(p.is_symlink() for p in (output,*output.parents))
    plan=json.loads((HERE/'full-submission.json').read_text())['plan']
    manifest_sha=sha(INPUT_MANIFEST)
    manifest=json.loads(INPUT_MANIFEST.read_text())
    assert manifest['includes_raw_cache_all_frames'] is True
    prefix='artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001/seed2027/cache-unpack/'
    cache=[r for r in manifest['files'] if r['bundle_relative_path'].startswith(prefix)]
    sidecars=[r for r in manifest['files'] if not r['bundle_relative_path'].startswith(prefix)]
    assert len(cache)==32677 and len(sidecars)==15
    rows={r['original_path']:r for r in manifest['files']}
    assert len(rows)==len(manifest['files'])==32692
    for row in manifest['files']:
        p=Path(row['bundle_relative_path'])
        assert not p.is_absolute() and '..' not in p.parts
        assert str(EVIDENCE/p)==row['original_path']
    cache_manifest=next(r for r in cache if r['bundle_relative_path'].endswith('/cache-v2/manifest.json'))
    assert cache_manifest['sha256']==plan['cache_manifest']['sha256']
    for suffix,key in (
      ('artifacts/rbf-all-class-final-refit-independent-byte-freeze-v1-20261004/seed2027/checkpoint','checkpoint'),
      ('artifacts/rbf-original-cache-CPU-metadata-export-v1-20261001/seed2027/events.json','events'),
      ('artifacts/rbf-original-joint-coupled-forest-GPU4-v3-source-20261001/independent-cloud-readback/source.bytes','source'),
    ):
        row=rows[str(EVIDENCE/suffix)]
        assert row['bytes']==plan[key]['bytes'] and row['sha256']==plan[key]['sha256']
    index=rows[str(EVIDENCE/'receipts/rbf-final-refit-three-seed-all-row-full-independent-numeric-acceptance-20261004.json')]
    assert index['sha256']==plan['numeric_reference_admission_sha256']
    archive=EVIDENCE/'artifacts/rbf-original-nested-cache-replay-input-readback-v1-20261001/seed2027/cache-v2.tar.gz'
    assert archive.stat().st_size==plan['cache_archive']['bytes'] and sha(archive)==plan['cache_archive']['sha256']
    output.mkdir()
    target=output/'input-sidecars.tar.gz'
    with tarfile.open(target,'x:gz',compresslevel=6) as package:
        for row in sidecars:
            path=Path(row['original_path'])
            assert not any(p.is_symlink() for p in (path,*path.parents))
            raw=path.read_bytes()
            assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
            member=tarfile.TarInfo(row['bundle_relative_path']);member.size=len(raw);member.mtime=0
            package.addfile(member,io.BytesIO(raw))
    seen=set()
    with tarfile.open(target,'r|gz') as package:
        for member in package:
            row=rows[str(EVIDENCE/member.name)]
            assert member.isfile() and member.name not in seen
            seen.add(member.name);raw=package.extractfile(member).read()
            assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
    assert seen=={r['bundle_relative_path'] for r in sidecars}
    assert sha(INPUT_MANIFEST)==manifest_sha
    (output/'input-members.json').write_bytes(INPUT_MANIFEST.read_bytes())
    result=dict(seed=2027,original_namespace=str(EVIDENCE),input_manifest_sha256=manifest_sha,
                input_manifest_bytes=INPUT_MANIFEST.stat().st_size,
                raw_cache_artifact=plan['cache_archive'],raw_cache_members=len(cache),
                raw_cache_restored_bytes=sum(r['bytes'] for r in cache),
                raw_cache_archive_full_SHA_rechecked=True,cache_restore_member_prefix=prefix,
                sidecar_members=len(sidecars),sidecar_raw_bytes=sum(r['bytes'] for r in sidecars),
                sidecar_archive_bytes=target.stat().st_size,sidecar_archive_sha256=sha(target),
                all_sidecar_member_bytes_verified=True,builder_sha256=sha(Path(__file__)),
                real_replay_outputs_verified=False,remote_CPU_environment_admitted=False,
                scientific_acceptance=False)
    (output/'preparation.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    print(json.dumps(build(args.output)))
