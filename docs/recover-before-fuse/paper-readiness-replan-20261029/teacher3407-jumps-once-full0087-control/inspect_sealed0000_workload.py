"""Source-only workload accounting for the live raw-label verifier's log gaps.

Counts recorded context sizes; performs no model, tree or teacher verification.
No statement about the current worker's exact program counter is inferred.
"""
from pathlib import Path
from collections import Counter
import datetime as dt
import hashlib
import json

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
ROOT=Path('/Volumes/Data/test/recover-before-fuse/teacher-v2-export-preparation/sequence0000-registered-metadata')
AUDIT=ROOT/'serialization-check/audit.jsonl'
AUDIT_SHA='edb017e8a4c720c4371146ada78c5db6c5f4ba94d30426eeaf753d5d5dd5b751'
ORACLE=REPO/'docs/recover-before-fuse/teacher-witness-payload-cache-candidate-20261027/relative-tolerance-contract-v2/control-inputs/source/independent-storage-v2/oracle.py'
ORACLE_SHA='686e72bf8180d90405da8070525a1bcb294871fb636fa6165d5fbc7d10ca8f78'


def main():
    target=HERE/'sealed0000-workload-accounting.json';assert not target.exists()
    assert hashlib.sha256(ORACLE.read_bytes()).hexdigest()==ORACLE_SHA
    rows=[];h=hashlib.sha256();size=0
    with AUDIT.open('rb') as f:
        for ordinal,raw in enumerate(f):
            h.update(raw);size+=len(raw);event=json.loads(raw)
            assert event['sequence_id']=='0000'
            labels=0;prefix_rows=0;nodes=0;maximum=0;components=Counter()
            for selection in event['allocation_trace']:
                training=selection['allocation_training'];context=training['causal_search_context']
                for record in training['candidates']:
                    local=context['components'][str(record['component'])]
                    labels+=1;prefix_rows+=local['prefix_count'];nodes+=local['nodes']
                    maximum=max(maximum,local['prefix_count'])
                    components[str(record['component'])]+=local['prefix_count']
            rows.append(dict(ordinal=ordinal,event_id=event['event_id'],labels=labels,
                selected_groups=len(event['allocation_trace']),
                recorded_before_prefix_rows_across_labels=prefix_rows,
                recorded_before_nodes_across_labels=nodes,largest_single_before_prefix_count=maximum,
                frozen_tree_constructions=2*labels,frozen_witness_loads=3*labels,
                prefix_verifications_lower_bound_if_witness_checks_hold=2*prefix_rows,
                largest_components_by_recorded_before_prefix_work=components.most_common(3)))
    assert h.hexdigest()==AUDIT_SHA and size==1098273867
    assert len(rows)==195 and sum(r['labels'] for r in rows)==133758
    assert sum(r['selected_groups'] for r in rows)==24289
    blocks=[]
    for first in range(0,len(rows),25):
        part=rows[first:first+25]
        blocks.append(dict(zero_based_ordinals=[first,first+len(part)-1],
            completed_event_counter_range=[first+1,first+len(part)],
            labels=sum(r['labels'] for r in part),
            selected_groups=sum(r['selected_groups'] for r in part),
            recorded_before_prefix_rows_across_labels=sum(r['recorded_before_prefix_rows_across_labels'] for r in part),
            prefix_verifications_lower_bound_if_witness_checks_hold=sum(r['prefix_verifications_lower_bound_if_witness_checks_hold'] for r in part),
            frozen_tree_constructions=sum(r['frozen_tree_constructions'] for r in part),
            frozen_witness_loads=sum(r['frozen_witness_loads'] for r in part),
            largest_single_before_prefix_count=max(r['largest_single_before_prefix_count'] for r in part)))
    result=dict(at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        input=dict(path=str(AUDIT),bytes=size,sha256=h.hexdigest()),
        frozen_oracle=dict(path=str(ORACLE),sha256=ORACLE_SHA),
        events=195,labels=133758,groups=24289,per_event=rows,per_log_interval=blocks,
        log_interval_events=25,
        current_worker_exact_event_or_stack_known=False,
        independent_numeric_acceptance=False,workload_counts_are_source_bound_recorded_context=True,
        lower_bound_basis='Two full RootTree constructions per label; after must retain all before prefixes if original operation_result checks pass.',
        CPU_growth_alone_proves_valid_progress=False,
        actual_execution_oracle_log_required_for_current_progress=True,
        running_tasks_modified=False)
    with target.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(report=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                         events=result['events'],labels=result['labels'],blocks=blocks)))


if __name__=='__main__':main()
