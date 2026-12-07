"""Account complete scorer transport/output storage; no resource admission or model computation."""
import collections
import datetime
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

HERE=Path(__file__).resolve().parent
GiB=1024**3

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    wheels=json.loads((HERE/'A100-scorer-runtime-wheel-package-20261021.json').read_text())
    assert sha(wheels['archive']['path'])==wheels['archive']['sha256']
    unpacked=0;seen=set()
    with tarfile.open(wheels['archive']['path'],'r|gz') as source:
        for member in source:
            assert member.isfile() and member.name in wheels['members'] and member.name not in seen
            raw=source.extractfile(member).read();pin=wheels['members'][member.name]
            assert len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256']
            with zipfile.ZipFile(io.BytesIO(raw)) as wheel:
                unpacked+=sum(m.file_size for m in wheel.infolist() if not m.is_dir())
            seen.add(member.name)
    assert seen==set(wheels['members'])
    results=[]
    for seed in (1337,3407):
        record=json.loads((HERE/f'A100-complete-scorer-payload-seed{seed}-20261021.json').read_text())
        assert sha(record['plan'])==record['plan_sha256'];plan=json.loads(Path(record['plan']).read_text())
        manifest_path=Path(plan['cases'][0]['cache_manifest']['path']);assert sha(manifest_path)==plan['cache_manifest_sha256'];manifest=json.loads(manifest_path.read_text())
        counts=collections.Counter();frames=collections.Counter()
        for frame in manifest['frames']:
            row=frame['metadata'];p=manifest_path.parent/row['path'];assert sha(p)==row['sha256'];meta=json.loads(p.read_text())
            assert type(frame['detections']) is int and 0<=frame['detections']<=64
            counts[meta['sequence_id']]+=frame['detections'];frames[meta['sequence_id']]+=1
        assert sum(counts.values())==manifest['detection_count'] and set(counts)==set(plan['sequences']) and sum(frames.values())==3986
        # Every source detection can enter at most once per sequence/delay;
        # original filtering may reduce this inventory, never increase it.
        rows=3*sum(counts.values())
        numeric_per_row=(203+9+81+5+9+1)*8
        assert numeric_per_row==2464
        json_per_row=936 # Existing finite float64 JSON envelope, <=9 context nodes.
        outputs=rows*(numeric_per_row+json_per_row)
        inputs=plan['cache_archive']['bytes']+sum(x['bytes'] for x in plan['cache_members'])+plan['source_metadata_archive']['bytes']+sum(x['bytes'] for x in plan['payload_members'].values())+plan['weights_archive']['bytes']
        deps=wheels['archive']['bytes']+sum(x['bytes'] for x in wheels['members'].values())+2*unpacked
        reserve=454501766510
        required=reserve+inputs+deps+3*outputs+8*GiB
        result=dict(seed=seed,checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=record['plan_sha256'],source_frames=3986,raw_detections=sum(counts.values()),per_sequence_detection_upper_bounds=dict(sorted(counts.items())),max_single_case_rows_upper_bound=max(counts.values()),raw_rows_all_three_delays_upper_bound=rows,numeric_array_bytes_per_row=numeric_per_row,JSON_bytes_per_row_envelope=json_per_row,uncompressed_numeric_and_score_bytes_envelope=outputs,input_coexistence_bytes=inputs,dependency_coexistence_bytes=deps,wheel_archive_sha256=wheels['archive']['sha256'],wheel_unpacked_bytes=unpacked,output_three_copy_bytes=3*outputs,teacher_reserve_bytes=reserve,safety_reserve_bytes=8*GiB,required_free_bytes=required,RAM_admission_floor_bytes=64*GiB,existing_48k_case_RAM_floor_assumption_supported=max(counts.values())<=48000,peak_RAM_or_disk_mathematically_proven=False,resource_admitted=False,resource_caps_added=False,scientific_acceptance=False,exclusions=['NPZ/tar/gzip headers and compression overhead','Receipt/report sizes and distribution metadata','Remote staging and shared live filesystem consumption'],next_requirement='Fresh complete resource observation and worker physical intersection after predecessors release GPUs; preserve existing teacher reserve, admission floors and caps.')
        target=HERE/f'full-scorer-seed{seed}-candidate-20261021/workload-sizing.json';assert not target.exists();target.write_text(json.dumps(result,indent=2)+'\n');results.append({k:result[k] for k in ['seed','raw_rows_all_three_delays_upper_bound','max_single_case_rows_upper_bound','required_free_bytes','existing_48k_case_RAM_floor_assumption_supported']})
    print(json.dumps(results))

if __name__=='__main__':main()
