"""Retire the old quartet only after the verified replacement has advanced on every lane."""
import json
from datetime import datetime,timezone

from collect_revised_coverage import CoverageReader,document
from prepare_compact_charge_quartet import PARENT,ROOT,WORKERS,FOUR_UNIT_BATCH,verify
from prepare_control_census import digest,encoded,save_once
from prepare_resumed_activation_task import collect


def lanes(c,tid):
    result = {}
    events = c._api('events.get_task_log',dict(task=tid,batch_size=10000,navigate_earlier=True,order='desc'))['events']
    for e in events:
        for line in e.get('msg','').splitlines():
            for text in line.split('V2V_CHARGE_STEP ')[1:]:
                if not text.startswith('{'):
                    continue
                row,_ = json.JSONDecoder().raw_decode(text)
                key = row['unit'],row['rank']
                if key in result:
                    assert result[key]['pid']==row['pid']
                    if row['activations']<=result[key]['activations']:
                        continue
                result[key] = row
    return result


def main():
    c = CoverageReader()
    oldreg = json.loads(PARENT.read_bytes())
    regs = [json.loads(p.read_bytes()) for p in ROOT.glob('resumed-activation-task-*.json')]
    reg, = [r for r in regs if r.get('compact_charge') and r['parent']==oldreg['task']
            and c.get_task(r['task'])['status'] in ('in_progress','completed')]
    new = c.get_task(reg['task'])
    old = c.get_task(oldreg['task'])
    assert verify(c,new)==reg['source_sha256']
    assert old['script']['entry_point']=='charge_quartet_eight.py' and digest(old['script']['diff'].encode())==oldreg['source_sha256']
    assert new['last_worker'] in WORKERS and new['last_worker']!=old['last_worker']
    collect(c,new,FOUR_UNIT_BATCH)
    profile,raw = document(c,new,'quartet-charge-control')
    assert profile['worker']==new['last_worker']
    current = lanes(c,new['id'])
    reported = {}
    for n in FOUR_UNIT_BATCH:
        rows = [current[n,i] for i in range(16)]
        assert len({r['pid'] for r in rows})==16 and all(r['activations']>0 for r in rows)
        assert sum(r['total_activations'] for r in rows)==profile['units'][str(n)]['activations']
        reported[n] = rows
    assert len({r['pid'] for group in reported.values() for r in group})==64
    if old['status']!='in_progress':
        print('predecessor',old['status'])
        return
    work = c._api('workers.get_all',{})['workers']
    running = {w['id']:(w.get('task') or {}).get('id') for w in work}
    assert new['status']=='completed' or running.get(new['last_worker'])==new['id']
    assert running.get(old['last_worker'])==old['id']
    old_receipts = collect(c,old,FOUR_UNIT_BATCH)
    previous = lanes(c,old['id'])
    receipt = dict(at=datetime.now(timezone.utc).isoformat(),previous=old['id'],replacement=new['id'],
                   verified_control=digest(raw),new_worker=new['last_worker'],previous_worker=old['last_worker'],
                   previous_receipts=old_receipts,previous_steps=list(previous.values()),replacement_steps=reported)
    path = ROOT/f'charge-cutover-{new["id"]}.json'
    if not path.exists():
        save_once(path,encoded(receipt))
    else:
        prior = json.loads(path.read_bytes())
        assert prior['previous']==old['id'] and prior['replacement']==new['id'] and prior['verified_control']==digest(raw)
    fresh = c._api('tasks.get_by_id',dict(task=new['id']))['task']
    assert fresh['status'] in ('in_progress','completed')
    print('verified concurrent progress, requesting stop for predecessor',old['id'],flush=True)
    print(c._api('tasks.stop',dict(task=old['id'],force=False)),flush=True)


if __name__=='__main__':
    main()
