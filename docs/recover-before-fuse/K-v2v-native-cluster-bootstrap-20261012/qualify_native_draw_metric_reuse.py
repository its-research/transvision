"""Qualify native matching reuse and ordered metric accumulation on sampled real frames."""
import argparse
import ast
from copy import copy
from datetime import datetime
from itertools import chain
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np

from materialize_native_cluster_draw import GT, PRED, SEQMAP, digest, materialize
from qualify_native_draw_threshold_plan import packed
from tools.event_track_v2x import evaluate_v2v4real_native_vehicle as evaluator

ROOT = Path(__file__).resolve().parent
COUNTS = ('n_gt', 'tp', 'fp', 'fn', 'id_switches')
KEYS = ('AMOTA', 'AMOTP', 'sAMOTA')


def instrument_overlaps(native):
    """Record binary64 terms before they are added by the pinned author implementation."""
    path = Path(native.__file__)
    tree = ast.parse(path.read_bytes(), filename=str(path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == 'trackingEvaluation')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'compute3rdPartyMetrics')
    target = ast.parse('self.total_cost += 1-c').body[0]
    for node in ast.walk(method):
        if not isinstance(node, ast.AugAssign) or ast.dump(node) != ast.dump(target):
            continue
        node.value = ast.Call(
            func=ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()),
                               attr='_record_overlap', ctx=ast.Load()),
            args=[node.value], keywords=[])
        break
    else:
        raise ValueError('pinned overlap accumulation was not found')
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(path), 'exec'), vars(native), namespace)
    return namespace[method.name]


def read_original(source, work):
    native = evaluator.load_native(source)
    original = native.trackingEvaluation.compute3rdPartyMetrics
    rows = []

    def traced(obj, threshold=-10000, recall_thres=1.0):
        result = original(obj, threshold, recall_thres)
        rows.append([packed((threshold, recall_thres, obj.MOTA, obj.MOTP, obj.sMOTA)),
                     [int(getattr(obj, k)) for k in COUNTS]])
        return result

    native.trackingEvaluation.compute3rdPartyMetrics = traced
    native.stat.plot = lambda self: None
    os.chdir(work/'AB3DMOT')
    result = native.evaluate('rbf_vehicle', native.mailpy.Mail(''), 1, True, False, 0.25,
                             evaluate_v2v4real=True, seq_eval_mode='all', v2v4real_split='val')
    (work/'original.json').write_text(json.dumps({'rows': rows, 'metrics': packed(result[k] for k in KEYS)}))


def ordered_overlap_total(terms):
    terms_in_native_order = np.concatenate(([0.0], *terms))
    # Keep the author’s left-to-right binary64 additions, including the initial zero.
    return np.add.accumulate(terms_in_native_order, out=terms_in_native_order)[-1]


def candidates(native, base, orders, *, overlap_cache=None, score_history=None,
               max_match_states=None, vectorized_overlap_accumulation=False):
    from functools import lru_cache

    if max_match_states is not None and (type(max_match_states) is not int or max_match_states <= 0):
        raise ValueError('a positive match-state cache limit is required')
    os.chdir(base/'AB3DMOT')
    obj = native.trackingEvaluation(t_sha='rbf_vehicle', mail=native.mailpy.Mail(''), cls='car',
        eval_3diou=True, eval_2diou=False, num_hypo=1, thres=0.25,
        evaluate_v2v4real=True, seq_eval_mode='all', v2v4real_split='val')
    assert obj.loadTracker() and obj.loadGroundtruth()
    assert obj.n_sequences == len(obj.tracker) == len(obj.groundtruth) == 9
    overlaps = overlap_cache(native, obj) if overlap_cache is not None else None
    compute = instrument_overlaps(native)
    states, indexed_sequences, track_ids = [], [], []
    for seq in obj.tracker:
        scores = {}
        tracks = tuple(chain.from_iterable(seq))
        positions = {id(track): i for i, track in enumerate(tracks)}
        for track in tracks:
            assert not track.valid
            scores.setdefault(track.track_id, []).append(track.score)
        states.append(scores)
        track_ids.append(tuple(track.track_id for track in tracks))
        indexed_sequences.append([[(positions[id(track)],track) for track in frame] for frame in seq])
    histories = ([score_history(scores, int(native.num_sample_pts) + 2) for scores in states]
                 if score_history is not None else None)

    def match(slot, active, valid):
        ids = track_ids[slot]
        previously_matched = frozenset(index for index in valid if ids[index] in active)
        return cached_match(slot, active, previously_matched)

    @lru_cache(maxsize=max_match_states)
    def cached_match(slot, active, previously_matched):
        chosen = [[(index,track) for index,track in frame if track.track_id in active]
                  for frame in indexed_sequences[slot]]
        item = copy(obj)
        item.n_sequences = 1
        item.n_frames = [obj.n_frames[slot]]
        item.groundtruth = [obj.groundtruth[slot]]
        item.dcareas = [obj.dcareas[slot]]
        tracks = [[copy(track) for _,track in frame] for frame in chosen]
        indexed_tracks = list(zip((i for i,_ in chain.from_iterable(chosen)),
                                  chain.from_iterable(tracks),strict=True))
        for index,track in indexed_tracks:
            track.valid = index in previously_matched
        item.tracker = [tracks]
        terms = []

        def record(term):
            terms.append(term)
            return term

        item._record_overlap = record
        item.reset()
        if overlaps is None:
            compute(item, -np.inf)
        else:
            overlaps.compute(slot, indexed_tracks, compute, item)
        folded = 0
        for term in terms:
            folded += term
        assert packed([folded]) == packed([item.total_cost])
        if vectorized_overlap_accumulation:
            terms = np.asarray(terms, dtype=np.float64)
        return (tuple(int(getattr(item, k)) for k in COUNTS), terms, item.scores,
                frozenset(index for index,track in indexed_tracks if track.valid))

    def advance(state, cutoff):
        active = set()
        for track, scores in state.items():
            average = native.sum(scores)/float(len(scores))
            state[track] = [average]*len(scores)
            if not average < cutoff:
                active.add(track)
        return frozenset(active)

    def active_tracks(order, state, pass_index, cutoff):
        if histories is None:
            return [advance(sequence, cutoff) for sequence in state]
        by_slot = {slot: histories[slot].active(pass_index, cutoff) for slot in dict.fromkeys(order)}
        return [by_slot[slot] for slot in order]

    def match_pass(order, active, valid):
        entries = [match(slot, chosen, marked)
                   for slot,chosen,marked in zip(order,active,valid,strict=True)]
        for marked, entry in zip(valid,entries,strict=True):
            marked.update(entry[3])
        return entries

    def step(entries, threshold, recall):
        n_gt, tp, fp, fn, switches = map(sum, zip(*(e[0] for e in entries), strict=True))
        if vectorized_overlap_accumulation:
            cost = ordered_overlap_total(e[1] for e in entries)
        else:
            cost = 0
            for term in chain.from_iterable(e[1] for e in entries):
                cost += term
        mota = 1-(fn+fp+switches)/float(n_gt) if n_gt else -np.inf
        smota = min(1,max(0,1-(fn+fp+switches-(1-recall)*n_gt)/float(recall*n_gt))) if n_gt else -np.inf
        motp = cost/float(tp) if tp else 0
        return [packed((threshold,recall,mota,motp,smota)), [n_gt,tp,fp,fn,switches]], (mota,motp,smota)

    reports = []
    for order in orders:
        state = [states[slot].copy() for slot in order] if histories is None else None
        valid = [set() for _ in order]
        active = active_tracks(order, state, 0, -10000)
        first = match_pass(order,active,valid)
        scores = list(chain.from_iterable(e[2] for e in first))
        gt = sum(e[0][1]+e[0][3] for e in first)
        thresholds, recalls = obj.getThresholds(scores, gt)
        rows = [step(first, -10000, 1.0)[0]]
        totals = [0,0,0]
        best_mota, best_threshold = 0, -10000
        for pass_index, (threshold, recall) in enumerate(zip(thresholds, recalls, strict=True), 1):
            active = active_tracks(order, state, pass_index, threshold)
            row, values = step(match_pass(order,active,valid), threshold, recall)
            rows.append(row)
            if values[0] > best_mota:
                best_mota, best_threshold = values[0], threshold
            for i,value in enumerate(values):
                totals[i] += value
        active = active_tracks(order, state, len(thresholds) + 1, best_threshold)
        rows.append(step(match_pass(order,active,valid), best_threshold, 1.0)[0])
        reports.append({'rows': rows, 'metrics': packed(x/(native.num_sample_pts-1) for x in totals)})
    return reports, cached_match.cache_info().misses


def qualify(source, cohort, output):
    source, cohort, output = (path.resolve() for path in (source,cohort,output))
    receipt = cohort/'independent-conversion.json'
    proof = json.loads(receipt.read_bytes())
    paths = [cohort/'converted'/f'{kind}.jsonl' for kind in ('predictions','ground_truth')]
    assert [digest(p) for p in paths] == [proof['predictions_sha256'],proof['ground_truth_sha256']]
    rows = {seq: [] for seq in evaluator.SEQUENCES}
    with paths[0].open() as a, paths[1].open() as b:
        for left,right in zip(a,b,strict=True):
            p,g = json.loads(left),json.loads(right)
            assert (p['sequence_id'],p['frame_index']) == (g['sequence_id'],g['frame_index'])
            selected = rows[p['sequence_id']]
            selected.append((p,g))
            selected.sort(key=lambda pair:len(pair[0]['objects'])*len(pair[1]['objects']),reverse=True)
            del selected[2:]
    assert all(len(sequence)==2 for sequence in rows.values())
    p,g = zip(*(row for seq in rows.values()
                for row in sorted(seq,key=lambda pair:pair[0]['frame_index'])),strict=True)
    frozen = ROOT/'shared-sequence-draws.npy'
    assert digest(frozen)==json.loads((ROOT/'frozen-draws-plan.json').read_bytes())['files'][frozen.name]
    draw_ids = [0,1,1000]
    orders = np.load(frozen,allow_pickle=False)[draw_ids].tolist()
    source_proof = evaluator.source_evidence(source)
    with TemporaryDirectory(prefix='v2v-draw-match-') as tmp:
        root = Path(tmp)
        base = root/'native'
        evaluator.write_native(p,base/PRED,True)
        evaluator.write_native(g,base/GT,False)
        shutil.copyfile(source/SEQMAP,base/SEQMAP)
        hashes = {str(path.relative_to(base)):digest(path) for path in base.rglob('*') if path.is_file()}
        env = dict(os.environ, NUMBA_DISABLE_JIT='1', OPENBLAS_NUM_THREADS='1',
                   MPLCONFIGDIR=str(root/'mpl'))
        reference, reference_seconds = [], []
        for draw,order in zip(draw_ids,orders,strict=True):
            work = root/f'draw-{draw}'
            materialize(base,work,order,hashes)
            started = perf_counter()
            process = subprocess.run([sys.executable,str(Path(__file__).resolve()),str(source),
                                      '--original',str(work)],env=env,capture_output=True,timeout=150)
            if process.returncode:
                raise RuntimeError(process.stderr.decode()[-4000:] or process.stdout.decode()[-4000:])
            reference.append(json.loads((work/'original.json').read_bytes()))
            reference_seconds.append(perf_counter()-started)
            print('NATIVE_REFERENCE_DRAW',draw,round(reference_seconds[-1],2),flush=True)
        native = evaluator.load_native(source)
        started = perf_counter()
        observed, misses = candidates(native,base,orders)
        candidate_seconds = perf_counter()-started
        print('NATIVE_CANDIDATE_SEQUENCE_STATES',misses,round(candidate_seconds,2),flush=True)
        comparisons = []
        for draw,author,candidate in zip(draw_ids,reference,observed,strict=True):
            assert len(author['rows'])==len(candidate['rows']), (draw,'threshold count')
            for index,(left,right) in enumerate(zip(author['rows'],candidate['rows'],strict=True)):
                assert left==right, (draw,index,left,right)
            assert author['metrics']==candidate['metrics'], (draw,author['metrics'],candidate['metrics'])
            comparisons.append(dict(draw_index=draw,thresholds=len(author['rows'])-2,
                                    metrics=dict(zip(KEYS,author['metrics'],strict=True))))
        assert evaluator.source_evidence(source)==source_proof
    report = dict(observed_at=datetime.now().astimezone().isoformat(),
        qualification_source_sha256=digest(Path(__file__)), conversion_sha256=digest(receipt),
        source=source_proof, fixture_frames=len(p), fixture_sequences=len(rows),
        draw_comparisons=comparisons, candidate_sequence_filter_states_computed=misses,
        original_sequence_passes=9*sum(len(report['rows']) for report in reference),
        original_draw_wall_seconds=reference_seconds, candidate_wall_seconds=candidate_seconds,
        candidate_wall_excludes_runtime_load=True,
        exact_counts_and_binary64_metrics=True, formal_draws_executed=0)
    with NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as stream:
        json.dump(report,stream,indent=2)
        stream.write('\n')
    Path(stream.name).replace(output)
    print(output,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--original',type=Path)
    parser.add_argument('--cohort',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.original:
        read_original(args.source,args.original)
    elif args.cohort and args.output:
        qualify(args.source,args.cohort,args.output)
    else:
        parser.error('--cohort and --output are required')
