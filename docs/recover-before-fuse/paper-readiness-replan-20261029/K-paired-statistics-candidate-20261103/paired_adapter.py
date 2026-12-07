"""Pure paired-report candidate; final source admission is a separate required gate.

No CLI, file reads, model calls or replacement of the current paper entry point.
Inputs are existing result records and corresponding independent evaluation reports.
The caller must first run the frozen validate_result and source/coverage acceptors.
"""
import math,json

SEEDS=(1337,2027,3407)
METRICS=('HOTA','AssA','DetA','IDF1','AMOTA','AMOTP','FP','FN','IDS','Frag')
COMMON=('protocol','detector_sha256','embedding_sha256','motion','roi',
        'frequency_hz','label_version','evaluator_sha256','amotp_definition')

def paired_report(records, evaluations, *, reference, baselines, expected_frames,
                  clusters, bootstrap):
    """All three required comparator roles must be explicitly supplied together.

    Cluster intervals describe mean paired per-sequence effects, not recomputed
    official aggregate HOTA/AMOTA. Deterministic controls are broadcast inside
    a sequence and never counted as additional independent samples.
    """
    if (set(baselines)!= {'strong_single','same_potential_topk','same_resource_mht'}
            or len(set(baselines.values())|{reference})!=4):
        raise ValueError('all three distinct mandatory comparator roles required')
    if (not expected_frames or set(clusters)!=set(expected_frames)
            or any(type(n) is not int or n<=0 for n in expected_frames.values())
            or any(not isinstance(c,str) or not c for c in clusters.values())):
        raise ValueError('complete explicit sequence/frame/cluster mapping required')
    rows=list(records)
    if not rows or len(rows)!=len(evaluations):
        raise ValueError('aligned result and independent evaluation records required')
    if set(r['method'] for r in rows)!=set(baselines.values())|{reference}:
        raise ValueError('missing or unexpected method')
    first=rows[0]
    if any(k not in first for k in COMMON):
        raise ValueError('missing original same-protocol identities')
    def identity(r):
        return json.dumps({k:r[k] for k in COMMON},sort_keys=True,
                          allow_nan=False,separators=(',',':'))
    if (any(any(k not in r for k in COMMON) for r in rows)
            or any(identity(r)!=identity(first) for r in rows)):
        raise ValueError('incomparable inputs/protocol/evaluator or AMOTP definition')
    if len({r['evidence_kind'] for r in rows})!=1 or first['evidence_kind'] not in ('real','fixture'):
        raise ValueError('mixed or unspecified fixture/real scope')
    groups={}
    for r,e in zip(rows,evaluations):
        if r.get('status')!='evaluated' or e.get('status')!='evaluated':
            raise ValueError('complete evaluations required')
        if e['protocol']!=r['protocol'] or e['metrics']!=r['metrics']:
            raise ValueError('result differs from independent evaluation')
        if (set(r['metrics'])!=set(METRICS) or any(type(x) not in (int,float)
                or not math.isfinite(x) for x in r['metrics'].values())):
            raise ValueError('complete finite aggregate metric vector required')
        if e.get('amotp_definition')!=r['amotp_definition']:
            raise ValueError('independent AMOTP definition differs')
        if type(r['deterministic']) is not bool:
            raise ValueError('explicit method determinism required')
        seq=e['per_sequence']
        if set(seq)!=set(expected_frames):
            raise ValueError('missing or extra sequence')
        for sid,s in seq.items():
            if (type(s['frames']) is not int or s['frames']!=expected_frames[sid]
                    or s['cluster']!=clusters[sid] or set(s['metrics'])!=set(METRICS)
                    or any(type(x) not in (int,float) or not math.isfinite(x)
                           for x in s['metrics'].values())):
                raise ValueError('sequence coverage, cluster or complete finite metrics differ')
        method=groups.setdefault(r['method'],{})
        seed=r['seed']
        if seed in method:
            raise ValueError('duplicate method/seed')
        if r['deterministic']:
            if seed is not None:raise ValueError('deterministic repetition is not a seed')
        elif type(seed) is not int or seed not in SEEDS:
            raise ValueError('original three training seeds required')
        method[seed]=(r,e)
    for method,g in groups.items():
        deterministic=next(iter(g.values()))[0]['deterministic']
        if (any(r['deterministic']!=deterministic for r,e in g.values())
                or set(g)!=({None} if deterministic else set(SEEDS))):
            raise ValueError('missing seed or mixed determinism')
    if set(groups[reference])!=set(SEEDS):
        raise ValueError('complete three-seed reference required')
    sequences=sorted(expected_frames)
    def values(method,metric):
        g=groups[method]
        return [[g[None if None in g else seed][1]['per_sequence'][sid]['metrics'][metric]
                 for sid in sequences] for seed in SEEDS]
    comparisons=[]
    for role,method in sorted(baselines.items()):
        metrics={}
        for metric in METRICS:
            left,right=values(reference,metric),values(method,metric)
            paired=[[a-b for a,b in zip(x,y)] for x,y in zip(left,right)]
            interval=bootstrap(left,right,clusters=[clusters[s] for s in sequences],seed=1337,draws=10000)
            metrics[metric]=dict(paired_seed_by_sequence_difference=paired,
                                descriptive_macro_sequence_interval=interval)
        comparisons.append(dict(role=role,baseline=method,metrics=metrics,
                                baseline_deterministic=None in groups[method]))
    return dict(kind='paired_sequence_statistics_candidate_v1',reference=reference,
                seeds=list(SEEDS),sequences=sequences,clusters=clusters,
                comparisons=comparisons,evidence_kind=first['evidence_kind'],
                official_aggregate_recomputed=False,source_acceptance_required=True,
                formal_same_resource_qualification_required=True,
                full_paper_qualified=False)
