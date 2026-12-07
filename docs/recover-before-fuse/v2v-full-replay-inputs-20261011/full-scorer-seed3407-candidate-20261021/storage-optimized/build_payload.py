"""Byte-bound source/metadata payload; no CUDA, tracker or task dispatch."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

HERE=Path(__file__).resolve().parent.parent.parent
REPO=HERE.parents[2]
EVIDENCE=Path('/Volumes/Data/test/recover-before-fuse')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    composition=HERE/'bound-run-composition-20261021/composed-runs.json'
    composed=json.loads(composition.read_text())
    cases=[r for r in composed['runs'] if r['seed']==3407 and r['split']=='official_test']
    assert len(cases)==3
    cache_receipt=json.loads((HERE/'A100-scorer-cache-package-seed3407-20261021.json').read_text())
    cache_package=Path(cache_receipt['package'])
    assert sha(cache_package)==cache_receipt['package_sha256']
    cache=json.loads(cache_package.read_text())
    native=HERE.parent/'v2v-native-training-3090-dependency-candidate-20261011'
    original=json.loads((native/'seed3407-checkpoint-SSH112-readback.json').read_text())
    qualification=json.loads((native/'seed3407-checkpoint-independent-qualification.json').read_text())
    assert original['task_id']==qualification['task_id']==cases[0]['checkpoint_task']
    assert qualification['registered_bytes_and_full_forward_accepted'] is True
    files={}
    def add(member,path,kind,original_path=None):
        path=Path(path).absolute()
        assert member not in files and path.is_file() and not any(p.is_symlink() for p in (path,*path.parents))
        files[member]=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),kind=kind,original_path=original_path)
    for path,pin in composed['source_sha256'].items():
        assert sha(path)==pin
        add('source/'+str(Path(path).relative_to(REPO)),path,'source')
    native_cache=REPO/'transvision/models/event_track_v2x/paper_native_cache.py'
    assert sha(native_cache)=='32eeeea76e48ed37e435c89ac8136538c2832863727c9a7dce9f3f1dc062bf8f'
    add('source/transvision/models/event_track_v2x/paper_native_cache.py',native_cache,'source')
    for local,name in [('full-scorer-seed3407-candidate-20261021/storage-optimized/score_complete_cache_CUDA.py','score_cache_core.py'),
                       ('full-scorer-seed3407-candidate-20261021/storage-optimized/verify_complete_cache_CUDA.py','verify_cache_scores.py')]:
        add(name,HERE/local,'entry')
    add('scorer_storage.py',HERE/'full-scorer-seed3407-candidate-20261021/storage-optimized/scorer_storage.py','entry')
    reference=EVIDENCE/'source-freezes/rbf-joint-identity-full-independent-numpy-v1-20261001/verify.py'
    provenance=native/'verify_native_checkpoint_relocated.py'
    assert sha(reference)=='cb86ff0ef14d78f75bc15de78683e7d2888310ae995e6447f70cbf41f15d0cf4'
    assert sha(provenance)=='149acd5fd5b8e029dde40fa944d4e2b0f50d17b965f332885f11fc18748e5e26'
    add('independent/reference.py',reference,'independent')
    add('independent/provenance.py',provenance,'independent')
    checkpoint=Path(cases[0]['checkpoint']['path'])
    assert sha(checkpoint)==qualification['checkpoint_sha256']
    add('checkpoint/checkpoint.json',checkpoint,'checkpoint')
    absolute=set()
    for case in cases:
        for name in ('configuration','schedule','nominal_admission'):
            record=case[name];assert sha(record['path'])==record['sha256'];absolute.add(record['path'])
        admission=json.loads(Path(case['nominal_admission']['path']).read_text())
        for record in admission.values():assert sha(record['path'])==record['sha256'];absolute.add(record['path'])
    for i,path in enumerate(sorted(absolute)):
        absolute_path=Path(path)
        assert absolute_path.is_relative_to(REPO/'docs/recover-before-fuse') or absolute_path.is_relative_to(EVIDENCE/'artifacts')
        add(f'absolute/{i:03d}',path,'absolute_metadata',str(absolute_path))
    output=EVIDENCE/'v2v3407-A100-complete-scorer-storage-payload-20261021'
    assert not output.exists();output.mkdir()
    archive=output/'source-metadata.tar.gz'
    with tarfile.open(archive,'x:gz',compresslevel=6) as target:
        for name,row in sorted(files.items()):
            raw=Path(row['path']).read_bytes();assert hashlib.sha256(raw).hexdigest()==row['sha256']
            info=tarfile.TarInfo(name);info.size=len(raw);info.mtime=0;info.mode=0o644
            target.addfile(info,io.BytesIO(raw))
    seen=set()
    with tarfile.open(archive,'r|gz') as source:
        for member in source:
            assert member.isfile() and member.name in files and member.name not in seen
            raw=source.extractfile(member).read();row=files[member.name]
            assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'];seen.add(member.name)
    assert seen==set(files)
    producer_plan=json.loads((HERE.parent/'recovery2027-a100-restart-20261020/full-replay-candidate/full-submission.json').read_text())['plan']
    plan=dict(seed=3407,split='official_test',world_size=4,complete_events_per_delay=1993,complete_events=5979,
        sequences=cache['sequences'],cases=cases,cache_manifest_sha256=cases[0]['cache_manifest']['sha256'],
        checkpoint_sha256=qualification['checkpoint_sha256'],weights_sha256=qualification['weights_sha256'],
        weights_archive=dict(task=original['task_id'],key='identity-training',
            bytes=original['registered_artifacts']['identity-training']['bytes'],
            sha256=original['registered_artifacts']['identity-training']['sha256']),
        provenance_sha256=sha(provenance),expected_GPU_UUIDs=producer_plan['threaded_optimization']['expected_GPU_UUIDs'],
        cache_archive=cache_receipt['archive'],cache_members=cache['members'],payload_members=files,
        source_metadata_archive=dict(path=str(archive),bytes=archive.stat().st_size,sha256=sha(archive)),
        resource_admitted=False,dispatch_authorized_by_this_plan=False,
        original_checkpoint_qualification_sha256=sha(native/'seed3407-checkpoint-independent-qualification.json'),
        raw_feature_and_support_independent_acceptance=False,branch_state_execution_authorized=False,
        full_replay_authorized_by_this_plan=False,scientific_acceptance=False)
    sizing=json.loads((HERE/'full-scorer-seed3407-candidate-20261021/workload-sizing.json').read_text())
    plan['storage_contract']=dict(score_format='gzip-jsonl-v1',transport_release_after_full_restore_verification=True,
        conservative_required_free_bytes=sizing['required_free_bytes']+16*1024**2,
        teacher_reserve_bytes=sizing['teacher_reserve_bytes'],RAM_floor_bytes=64*1024**3,
        compression_savings_assumed_for_admission=False,extra_storage_metadata_allowance_bytes=16*1024**2)
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    record=dict(plan=str(output/'plan.json'),plan_sha256=sha(output/'plan.json'),
        source_metadata_archive=plan['source_metadata_archive'],cache_archive=plan['cache_archive'],
        payload_files=len(files),all_payload_member_bytes_verified=True,
        GPU_execution_started=False,scientific_acceptance=False)
    local=HERE/'A100-complete-scorer-storage-payload-seed3407-20261021.json';assert not local.exists()
    local.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))


if __name__=='__main__':main()
