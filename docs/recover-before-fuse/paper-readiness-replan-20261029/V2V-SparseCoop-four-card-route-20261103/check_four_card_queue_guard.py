"""Linux synthetic dispatch protocol only; no ClearML or GPU calls."""
import copy
import datetime
import hashlib
import json
from pathlib import Path
import platform
from four_card_queue_guard import MASKS, Q4, Q8, WHOLE, candidates


def main():
    assert platform.system()=='Linux'
    now=datetime.datetime(2026,11,3,15,0,tzinfo=datetime.timezone.utc)
    workers=[dict(id=name,last_activity_time=now.isoformat(),task=None,
                  queues=[] if name==WHOLE else [dict(id=Q4)]) for name in MASKS]
    queues=[dict(id=Q4,entries=[]),dict(id=Q8,entries=[])]
    both=candidates(workers,queues,now)
    assert len(both['eligible_workers'])==2
    workers[0]['task']=dict(id='unrelated-front-work')
    one=candidates(workers,queues,now)
    assert one['eligible_workers']==['ubuntu26-2:gpu4,5,6,7']
    rejected=[]
    cases=[]
    changed=copy.deepcopy(workers);changed[2]['task']=dict(id='whole-machine-work');cases.append(('whole-worker',changed,queues))
    changed=copy.deepcopy(workers);changed[1]['task']=dict(id='rear-work');cases.append(('both-busy',changed,queues))
    changed=copy.deepcopy(workers);changed[1]['last_activity_time']=(now-datetime.timedelta(seconds=90)).isoformat();cases.append(('stale',changed,queues))
    changed=copy.deepcopy(workers);changed[1]['last_activity_time']=(now+datetime.timedelta(seconds=1)).isoformat();cases.append(('future',changed,queues))
    changed=copy.deepcopy(workers);changed.append(copy.deepcopy(changed[1]));cases.append(('duplicate-worker',changed,queues))
    changed=copy.deepcopy(workers);changed.append(dict(id='unexpected-consumer',queues=[dict(id=Q4)]));cases.append(('foreign-consumer',changed,queues))
    changed=copy.deepcopy(queues);changed[1]['entries']=[dict(task='pending-whole')];cases.append(('eight-queue-pending',workers,changed))
    changed=copy.deepcopy(queues);changed[0]['entries']=[dict(task='pending-four')];cases.append(('four-queue-pending',workers,changed))
    for label,ws,qs in cases:
        try:candidates(ws,qs,now)
        except ValueError:rejected.append(label)
        else:raise AssertionError(label)
    sources={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
             for name in ('four_card_queue_guard.py','check_four_card_queue_guard.py')}
    report=dict(positive_cases=2,rejected=rejected,source_SHA256=sources,synthetic_only=True,
                live_resources_queried=False,task_created=False,Mac_computation=False)
    Path('queue-guard-controls.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
