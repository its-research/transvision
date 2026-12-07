"""Build the cohort from joined units, run native conversion and independently verify every export."""
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import sys
import torch
import numpy as np

ROOT = Path(__file__).resolve().parent
DOCS = ROOT.parents[1]
sys.path.insert(0,str(DOCS/'V2V-original-pose-attestation-candidate-20261027'))
from prediction_precision_control import independent
from validate_bound_oneway import PIN, CONTRACT, OriginalPoseAttestor, HERE, SOURCE
sys.path.insert(0,str(DOCS.parents[1]/'tools/event_track_v2x'))
import evaluate_v2v4real_native_vehicle as native

OUT=Path('/Volumes/Data/test/recover-before-fuse/V2V-nine-cohort-native-evaluation')
Q=DOCS/'V2V-qualified-native-evaluation-inputs-20261027/qualified-five-frame-bindings-once/evaluation-input-identity-and-gaps.json'
CAL=OUT.parent/'artifacts/v2v4real-native-official-test-actual-GT-nominal-conversion-20261011'
INDEX=json.loads((ROOT/'revised-coverage-index.json').read_bytes())['joined']


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def main(group):
    torch.set_num_threads(1)
    dst=OUT/f'cohort{group}'
    dst.mkdir(exist_ok=True)
    spec=json.loads((CAL/'conversion-input.json').read_bytes())
    spec.pop('original_source_projection')
    spec.update(kind='v2v4real_pinned_original_pose_conversion_v2',fixture=False,prediction_class_mapping={'car':'vehicle'})
    combined=dst/'world.jsonl'
    cases=json.loads(Q.read_bytes())['qualified_cases']
    joins=[]
    with combined.open('wb') as sink:
        for u in range(group*9,group*9+9):
            row=INDEX[u]
            assert row['unit']==u and native.sha(ROOT/row['proof'])==row['sha256']
            if u<5:
                case=cases[u]
                p=Path(case['predictions']['path'])
                assert native.sha(p)==case['predictions']['sha256'] and case['database']['sha256']==row['database_sha256']
            else:
                p=OUT/f'unit{u}.jsonl.gz'
                proof=json.loads((OUT/f'unit{u}-export.json').read_bytes())
                assert proof['database']==row['database_sha256'] and native.sha(p)==proof['output']
            count=0
            with (gzip.open(p,'rb') if p.suffix=='.gz' else p.open('rb')) as stream:
                for line in stream:
                    frame=json.loads(line)
                    for obj in frame['predictions']:
                        obj.pop('covariance',None)
                    sink.write(json.dumps(frame,separators=(',',':'),allow_nan=False).encode()+b'\n')
                    count+=1
            assert count==row['events']
            joins.append(dict(unit=u,database=row['database_sha256'],proof=row['sha256'],events=count))
    spec['predictions']=dict(path=str(combined),sha256=native.sha(combined))
    manifest=dst/'inputs.json'
    write(manifest,spec)
    conv=dst/'converted'
    print('native conversion start',group,flush=True)
    native.convert(manifest,native.sha(manifest),SOURCE,conv)
    print('independent readback start',group,flush=True)
    att=OriginalPoseAttestor(HERE/'source-pins.json',PIN)
    assert native.sha(conv/'ground_truth.jsonl')==native.sha(CAL/'conversion/ground_truth.jsonl')
    ids={}
    frames=objects=0
    with combined.open() as src,(conv/'predictions.jsonl').open() as target:
        for l,r in zip(src,target,strict=True):
            frame=json.loads(l)
            actual=json.loads(r)
            key=frame['sequence_id'],frame['frame_id']
            mapping=att.mapping[key]
            sid=mapping['native_sequence_id']
            assert (actual['sequence_id'],actual['frame_index'])==(sid,mapping['native_frame_index'])
            assert frame['box_reference_timestamp_us']==mapping['box_reference_timestamp_us']
            matrix=att.require_record(att.records[key],contract=CONTRACT)
            seqids=ids.setdefault(sid,{})
            for obj,box in zip(frame['predictions'],actual['objects'],strict=True):
                identity=(type(obj['track_id']).__name__,str(obj['track_id']))
                assert box['track_id']==seqids.setdefault(identity,len(seqids)) and box['score']==obj['score']
                assert obj['class_label']=='car' and box['class_label']=='vehicle' and box['bbox_2d']==[0,0,0,0]
                expected_corners,expected_box=independent(obj['mean'],matrix)
                # Reopen the native projection for explicit comparison of every pre-export corner.
                calculated=world(obj['mean'],matrix)
                np.testing.assert_array_equal(calculated[0],expected_corners)
                np.testing.assert_array_equal(box['box_hwlxyzry'],expected_box)
                objects+=1
            frames+=1
            if frames%100==0:
                print('readback step',group,frames,1993,objects,flush=True)
    assert frames==1993 and len(ids)==9 and att.recheck_sources()
    receipt=dict(group=group,seed=(1337,2027,3407)[group//3],delay_ms=(0,100,200)[group%3],
                 frames=frames,objects=objects,sequences=len(ids),joined_units=joins,
                 input_sha256=native.sha(manifest),converted_manifest_sha256=native.sha(conv/'manifest.json'),
                 predictions_sha256=native.sha(conv/'predictions.jsonl'),ground_truth_sha256=native.sha(conv/'ground_truth.jsonl'))
    write(dst/'independent-conversion.json',receipt)
    print('independent conversion passed',group,frames,objects,flush=True)


if __name__=='__main__':
    group=int(sys.argv[1])
    with (OUT/f'cohort{group}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        completed=OUT/f'cohort{group}/independent-conversion.json'
        if completed.exists():
            receipt=json.loads(completed.read_bytes())
            assert receipt['converted_manifest_sha256']==native.sha(completed.parent/'converted/manifest.json')
        else:
            world,_=native.load_geometry(SOURCE)
            main(group)
