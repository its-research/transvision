"""Compare the fixed evaluator with identical, typed 3D IoUs reused across passes."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
from struct import pack
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np

from collect_native_m1 import ROOT, file_digest
from package_native_recovery import OUT, SOURCE
from tools.event_track_v2x import evaluate_v2v4real_native_vehicle as evaluator


def reuse_iou(native):
    original_iou = native.iou
    compute_metrics = native.trackingEvaluation.compute3rdPartyMetrics
    counts = Counter()

    def compute(self, *args, **kwargs):
        if not hasattr(self, '_qualified_overlap'):
            positions = {}
            tables = []
            for truth, pred in zip(self.groundtruth, self.tracker, strict=True):
                for gt_frame, pred_frame in zip(truth, pred, strict=True):
                    frame = len(tables)
                    tables.append((np.empty((len(gt_frame), len(pred_frame)), dtype=np.float64),
                                   np.zeros((len(gt_frame), len(pred_frame)), dtype=np.uint8)))
                    positions.update((id(obj), (frame, i)) for i, obj in enumerate(gt_frame))
                    positions.update((id(obj), (frame, j)) for j, obj in enumerate(pred_frame))
            self._qualified_overlap = positions, tables
            pair_objects = sum(len(frame) for source in (self.groundtruth,self.tracker)
                               for sequence in source for frame in sequence)
            assert len(positions) == pair_objects
            counts['matrix_bytes'] += sum(values.nbytes+tags.nbytes for values,tags in tables)

        positions, tables = self._qualified_overlap

        def iou(a, b, metric='giou_3d'):
            assert metric == 'iou_3d'
            frame, i = positions[id(a)]
            other_frame, j = positions[id(b)]
            assert frame == other_frame
            values, tags = tables[frame]
            tag = tags[i, j]
            if tag:
                counts['hits'] += 1
                value = values[i, j]
                return value if tag == 2 else float(value)
            value = original_iou(a, b, metric=metric)
            assert type(value) in (float, np.float64)
            values[i, j] = value
            tags[i, j] = 2 if type(value) is np.float64 else 1
            counts['original_calls'] += 1
            return value

        native.iou = iou
        try:
            return compute_metrics(self, *args, **kwargs)
        finally:
            native.iou = original_iou

    native.trackingEvaluation.compute3rdPartyMetrics = compute
    return counts


def backend(folder, candidate):
    native = evaluator.load_native(SOURCE)
    counts = reuse_iou(native) if candidate else None
    os.chdir(folder/'AB3DMOT')
    started = perf_counter()
    metrics = native.evaluate('rbf_vehicle', native.mailpy.Mail(''), 1, True, False, 0.25,
                              evaluate_v2v4real=True, seq_eval_mode='all', v2v4real_split='val')
    (folder/'qualification.json').write_text(json.dumps(dict(metrics=metrics,
        seconds=perf_counter()-started, overlap_counts=dict(counts) if counts is not None else None)))


def qualify(group, full):
    folder = OUT/'m4'/f'cohort{group}'
    proof = json.loads((folder/'independent-conversion.json').read_bytes())
    paths = [folder/'converted'/f'{name}.jsonl' for name in ('predictions', 'ground_truth')]
    assert [file_digest(p) for p in paths] == [proof['predictions_sha256'], proof['ground_truth_sha256']]
    sequences = defaultdict(list)
    with paths[0].open('rb') as pred, paths[1].open('rb') as truth:
        for a, b in zip(pred, truth, strict=True):
            p, gt = json.loads(a), json.loads(b)
            assert (p['sequence_id'], p['frame_index']) == (gt['sequence_id'], gt['frame_index'])
            sequences[p['sequence_id']].append((p, gt))
    assert len(sequences)==9 and sum(map(len,sequences.values()))==1993
    selected = sequences.values() if full else [sorted(rows, key=lambda pair:
                   len(pair[0]['objects'])*len(pair[1]['objects']), reverse=True)[:2]
                   for rows in sequences.values()]
    predictions, truth = zip(*(pair for rows in selected for pair in rows), strict=True)
    with TemporaryDirectory(prefix='v2v-native-iou-') as temporary:
        root = Path(temporary)
        results = {}
        for label in ('original','reuse'):
            work = root/label
            evaluator.write_native(truth, work/'AB3DMOT/scripts/KITTI/v2v4real_val_label', False)
            evaluator.write_native(predictions, work/'AB3DMOT/results/v2v4real/rbf_vehicle/data_0', True)
            shutil.copyfile(SOURCE/evaluator.SEQMAP, work/evaluator.SEQMAP)
            env = dict(os.environ, NUMBA_DISABLE_JIT='1', PYTHONDONTWRITEBYTECODE='1',
                       MPLCONFIGDIR=str(work/'matplotlib-cache'))
            with (work/'native.log').open('w') as log:
                process = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                    '--backend', str(work), '--mode', label], env=env, stdout=log, stderr=subprocess.STDOUT)
            if process.returncode:
                raise RuntimeError((work/'native.log').read_text()[-3200:])
            entry = json.loads((work/'qualification.json').read_bytes())
            summaries = {str(p.relative_to(work)):file_digest(p)
                         for p in work.glob('AB3DMOT/results/**/summary*.txt')}
            assert summaries
            results[label] = dict(entry, summary_sha256=summaries)
            print('M4_IOU_QUALIFICATION',label,entry['seconds'],flush=True)
        before, after = (results[label]['metrics'] for label in ('original', 'reuse'))
        assert before.keys() == after.keys() == {'AMOTA', 'AMOTP', 'sAMOTA'}
        assert all(pack('>d',before[k]) == pack('>d',after[k]) for k in before)
        assert results['original']['summary_sha256']==results['reuse']['summary_sha256']
        assert results['reuse']['overlap_counts']['hits']>0
    report = dict(observed_at=datetime.now().astimezone().isoformat(),group=group,source_files=evaluator.source_evidence(SOURCE),
                  qualification_source_sha256=file_digest(Path(__file__)),full_cohort=full,
                  retained_input_frames=len(predictions),source_predictions_sha256=proof['predictions_sha256'],
                  source_ground_truth_sha256=proof['ground_truth_sha256'],results=results)
    output=ROOT/f'm4-native-iou-evaluator-{group}-{"full" if full else "sample"}.json'
    with NamedTemporaryFile(mode='w',dir=ROOT,delete=False) as f:
        json.dump(report,f,indent=2); f.write('\n')
    Path(f.name).replace(output)
    print(output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group',type=int,choices=range(9),default=6)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--backend',type=Path)
    parser.add_argument('--mode',choices=('original','reuse'))
    args=parser.parse_args()
    if args.backend:
        backend(args.backend,args.mode=='reuse')
    else:
        qualify(args.group,args.full)
