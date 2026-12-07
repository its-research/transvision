"""Reconstruct the 18 native text streams per cohort and compare with the evaluation host."""
import hashlib
import json
from pathlib import Path
import subprocess

from stage_metric_cohort import OUT, REMOTE, SSH
from sync_native_receipts import EVIDENCE
from read_native_metric_receipt import digest

PRED=Path('AB3DMOT/results/v2v4real/rbf_vehicle/data_0')
GT=Path('AB3DMOT/scripts/KITTI/v2v4real_val_label')


def expected(converted,role):
    states={f'{idx:04d}':hashlib.sha256() for idx in range(9)}
    counts=events=0
    with (converted/(role+'.jsonl')).open() as stream:
        for frame in map(json.loads,stream):
            events+=1
            acc=states[frame['sequence_id']]
            for box in frame['objects']:
                cols=[frame['frame_index'],box['track_id'],'Car',0,0,0]+box['bbox_2d']+box['box_hwlxyzry']
                if role=='predictions':
                    cols.append(box['score'])
                acc.update((' '.join(str(c) for c in cols)+'\n').encode())
                counts+=1
    assert events==1993
    root=PRED if role=='predictions' else GT
    return {str(root/(seq+'.txt')):h.hexdigest() for seq,h in states.items()},counts


def main():
    records=[]
    for g in range(9):
        folder=OUT/f'cohort{g}'
        proof=json.loads((folder/'independent-conversion.json').read_bytes())
        pred,objs=expected(folder/'converted','predictions')
        gt,labels=expected(folder/'converted','ground_truth')
        target={**pred,**gt}
        assert objs==proof['objects'] and labels==31419
        if g<2:
            actual={name:digest(folder/'formal'/name) for name in target}
        else:
            cmd='cd '+REMOTE+f'/cohort{g}/formal && sha256sum '+' '.join(target)
            raw=subprocess.check_output(SSH+[cmd],text=True)
            actual={name:h for h,name in (line.split() for line in raw.splitlines())}
        if actual!=target:
            raise ValueError(f'native evaluator input mismatch in cohort {g}')
        records.append(dict(seed=proof['seed'],delay_ms=proof['delay_ms'],frames=1993,predictions=objs,
                            gt_objects=labels,native_text_sha256=target,conversion_sha256=digest(folder/'independent-conversion.json')))
        print('verified',g,objs,flush=True)
    (EVIDENCE/'native-evaluator-input-readback.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':
    main()
