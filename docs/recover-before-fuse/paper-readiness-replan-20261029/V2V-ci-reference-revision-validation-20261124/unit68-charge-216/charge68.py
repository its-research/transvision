"""Run eight charge-replay ranks with durable per-rank progress."""
from contextlib import closing
import json
import os
from pathlib import Path
import sys
import time

import charge68_index as idx
from charge_rank_steps import RankSteps

OUT=Path('/result')
I=Path('/inputs')
STEPS=OUT/'steps'


class DurableSteps(RankSteps):
    def __init__(self,unit,rank,total):
        assert unit==68
        self.path=STEPS/f'rank-{rank}.jsonl'
        self.fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        super().__init__(unit,rank,total)

    def emit(self,phase):
        row=dict(self.data,phase=phase,unix_ns=time.time_ns())
        buf=(json.dumps(row,separators=(',',':'))+'\n').encode()
        assert os.write(self.fd,buf)==len(buf)
        if phase in ('start','working','activations_complete') or self.data['activations']%64==0:
            os.fdatasync(self.fd)
        if phase in ('start','working','activations_complete') or self.data['activations']==1 or time.monotonic()-self.last>25:
            print('V2V_CHARGE_STEP',row,flush=True)
            self.last=time.monotonic()

    def complete(self):
        self.data['activations']+=1
        self.emit('verified_activation')


def init_rank(barrier):
    import parallel_activation_charges as engine
    import charge_rank_steps
    engine.init_rank(barrier)
    charge_rank_steps.RankSteps=DurableSteps
    engine.readonly=idx.indexed


def main():
    import parallel_activation_charges as engine
    assert sys.version_info[:2]==(3,12) and __debug__ and len(os.sched_getaffinity(0))>=8
    stage=json.loads((I/'stage.json').read_bytes())
    assert all(idx.sha(I/name)==pin for name,pin in stage['files'].items())
    manifest=I/'unit68.json'
    spec=json.loads(manifest.read_bytes())
    assert spec['case']['unit']==68 and idx.PIN==spec['database_sha256']
    idx.prepare()
    with closing(idx.indexed(idx.DB)) as db:
        # Read an independent total from each archived event's committed component audit.
        counts=[len(json.loads(raw)['components']) for raw, in db.execute('SELECT audit FROM events ORDER BY ordinal')]
        assert len(counts)==spec['case']['events']
    engine.init_rank=init_rank
    engine.readonly=idx.indexed
    result=engine.check(idx.DB,manifest,idx.sha(manifest),workers=8)
    assert result['events']==len(counts) and result['component_activations']==sum(counts)
    assert result['database_sha256']==spec['database']['sha256']==idx.sha(idx.DB)
    pins={}
    for shard in result['rank_processes']:
        rank=shard['rank']
        path=STEPS/f'rank-{rank}.jsonl'
        rows=[json.loads(line) for line in path.read_bytes().splitlines()]
        assert all(r['unit']==68 and r['rank']==rank and r['pid']==shard['pid'] and r['total_activations']==shard['activations'] for r in rows)
        assert rows[0]['phase']=='start' and rows[-1]['phase']=='activations_complete'
        assert rows[-1]['activations']==shard['activations']
        assert [r['activations'] for r in rows if r['phase']=='verified_activation']==list(range(1,shard['activations']+1))
        pins[path.name]=idx.sha(path)
    assert len(pins)==len(set(r['pid'] for r in result['rank_processes']))==8
    result.update(unit=68,host=stage['host'],archive=spec['archive'],workers=8,step_log_sha256=pins,
                  verified_per_activation=True,stage_sha256=idx.sha(I/'stage.json'),index_readback_sha256=idx.sha(OUT/'index-readback.json'))
    idx.write('unit68-activation-charges.json',result)
    print('charge receipt verified',result['component_activations'],result['state_charges'],flush=True)


if __name__=='__main__':main()
