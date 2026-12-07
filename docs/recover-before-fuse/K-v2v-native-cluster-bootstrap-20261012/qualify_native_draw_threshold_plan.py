"""Check whether sequence-level first-pass scores reproduce native draw thresholds."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from materialize_native_cluster_draw import GT, PRED, SEQMAP, digest, materialize
from tools.event_track_v2x import evaluate_v2v4real_native_vehicle as evaluator

ROOT = Path(__file__).resolve().parent


def packed(values):
    return [float(v).hex() for v in values]


def binary64_digest(values):
    return hashlib.sha256(np.asarray(values, dtype='<f8').tobytes()).hexdigest()


def capture(source, work):
    native = evaluator.load_native(source)
    original = native.trackingEvaluation.getThresholds

    class Captured(Exception):
        pass

    def record(obj, scores, total, *args, **kwargs):
        thresholds, recalls = original(obj, scores, total, *args, **kwargs)
        report = dict(matched_scores=packed(scores), ground_truth_total=int(total),
                      thresholds=packed(thresholds), recall_grid=packed(recalls))
        (work/'threshold-plan.json').write_text(json.dumps(report))
        raise Captured

    native.trackingEvaluation.getThresholds = record
    os.chdir(work/'AB3DMOT')
    try:
        native.evaluate('rbf_vehicle',native.mailpy.Mail(''),1,True,False,0.25,
                        evaluate_v2v4real=True,seq_eval_mode='all',v2v4real_split='val')
    except Captured:
        return
    raise ValueError('native threshold planning stage was not reached')


def qualify(source, cohort, output):
    receipt_path = cohort/'independent-conversion.json'
    receipt = json.loads(receipt_path.read_bytes())
    pred, gt = (cohort/'converted'/f'{kind}.jsonl' for kind in ('predictions','ground_truth'))
    assert [digest(pred),digest(gt)]==[receipt['predictions_sha256'],receipt['ground_truth_sha256']]
    selected = {}
    with pred.open() as a, gt.open() as b:
        for left,right in zip(a,b,strict=True):
            p,g = json.loads(left),json.loads(right)
            seq = p['sequence_id']
            assert (seq,p['frame_index'])==(g['sequence_id'],g['frame_index'])
            choices = selected.setdefault(seq,[])
            choices.append((p,g))
            choices.sort(key=lambda item:len(item[0]['objects'])*len(item[1]['objects']),reverse=True)
            del choices[2:]
    slots = list(evaluator.SEQUENCES)
    assert sorted(selected)==sorted(slots) and sum(map(len,selected.values()))==18
    frozen = ROOT/'shared-sequence-draws.npy'
    plan = json.loads((ROOT/'frozen-draws-plan.json').read_bytes())
    assert digest(frozen)==plan['files'][frozen.name]
    indices = np.load(frozen,allow_pickle=False)
    source_proof = evaluator.source_evidence(source)
    native_env = dict(os.environ,NUMBA_DISABLE_JIT='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with TemporaryDirectory(prefix='v2v-draw-threshold-') as tmp:
        root = Path(tmp)
        native_env['MPLCONFIGDIR'] = str(root/'mpl')
        base = root/'original'
        fixture = (
            pair
            for slot in slots
            for pair in sorted(selected[slot], key=lambda item: item[0]['frame_index'])
        )
        predictions,truth = zip(*fixture,strict=True)
        evaluator.write_native(predictions,base/PRED,True)
        evaluator.write_native(truth,base/GT,False)
        shutil.copyfile(source/SEQMAP,base/SEQMAP)
        hashes = {str(f.relative_to(base)):digest(f) for f in base.rglob('*') if f.is_file()}

        def original_plan(label,order):
            work = root/label
            materialize(base,work,order,hashes)
            command = [sys.executable,str(Path(__file__).resolve()),'--source',str(source),'--capture',str(work)]
            process = subprocess.run(command,env=native_env,capture_output=True,text=True,timeout=90)
            if process.returncode:
                raise RuntimeError(process.stderr or process.stdout[-2000:])
            return json.loads((work/'threshold-plan.json').read_bytes())

        parts = []
        for slot in range(9):
            repeated = original_plan(f'slot-{slot}',[slot]*9)
            scores = repeated['matched_scores']
            assert repeated['ground_truth_total']%9==0 and len(scores)%9==0
            count = len(scores)//9
            assert scores==scores[:count]*9
            parts.append(dict(scores=scores[:count],ground_truth_total=repeated['ground_truth_total']//9))
            print('NATIVE_THRESHOLD_SEQUENCE',slot,count,flush=True)
        native = evaluator.load_native(source)
        records = []
        for i in (0,1,1000):
            order = indices[i].tolist()
            observed = original_plan(f'draw-{i}',order)
            scores = [score for slot in order for score in parts[slot]['scores']]
            total = sum(parts[slot]['ground_truth_total'] for slot in order)
            assert observed['matched_scores']==scores and observed['ground_truth_total']==total
            thresholds, recalls = native.trackingEvaluation.getThresholds(None,[float.fromhex(x) for x in scores],total)
            assert observed['thresholds']==packed(thresholds) and observed['recall_grid']==packed(recalls)
            records.append(dict(draw_index=i,indices=order,matched_scores=len(scores),
                                unique_recall_steps=len(recalls),ground_truth_total=total,
                                matched_scores_sha256=binary64_digest(list(map(float.fromhex,scores))),
                                thresholds_sha256=binary64_digest(thresholds),
                                recall_grid_sha256=binary64_digest(recalls)))
        # Derive the data-dependent cutoffs for all frozen draw orders from the same sample.
        # This counts threshold opportunities. It does not evaluate matches at those cutoffs.
        sample_scores = [list(map(float.fromhex, part['scores'])) for part in parts]
        unique_thresholds = set()
        native_threshold_calls = 0
        for order in indices:
            scores = [score for slot in order for score in sample_scores[slot]]
            total = sum(parts[slot]['ground_truth_total'] for slot in order)
            thresholds, _ = native.trackingEvaluation.getThresholds(None,scores,total)
            unique_thresholds.update(packed(thresholds))
            native_threshold_calls += len(thresholds)
    assert evaluator.source_evidence(source)==source_proof
    proof=dict(observed_at=datetime.now().astimezone().isoformat(),source=source_proof,
               source_code_sha256=digest(Path(__file__)),conversion_sha256=digest(receipt_path),
               fixture_frames=18,fixture_sequences=9,sequence_first_passes=len(parts),
               verified_draws=records,matched_scores_and_thresholds_bitwise_equal=True,
               threshold_plans_from_fixture=len(indices),
               fixture_threshold_evaluation_opportunities=native_threshold_calls,
               fixture_distinct_threshold_values=len(unique_thresholds),
               formal_draws_executed=0,full_metric_reduction_qualified=False)
    with NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as stream:
        json.dump(proof,stream,indent=2)
        stream.write('\n')
    Path(stream.name).replace(output)
    print(output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--cohort',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--capture',type=Path)
    args=p.parse_args()
    if args.capture:
        capture(args.source,args.capture)
    elif args.cohort and args.output:
        qualify(args.source,args.cohort,args.output)
    else:
        p.error('--cohort and --output are required')
