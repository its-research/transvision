"""Reopen the terminal receipts and extend the current revised index on 216."""
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile

BASE = Path('/run/media/lbin/data/recover-before-fuse/V2V-unit62-acceptance-20261127')
HOST = 'lbin-LEGION-REN7000K-26IOB'
REV = 'ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'
DB = '90b59b6ce3250a2f7180c87b6e96fb14879171015fe0328009b9495d93f815ce'
PROOF = 'unit62-revised-six-check-join.json'
NAMES = {
    'join-terminal.json':'join-once/terminal.json', PROOF:'join-once/'+PROOF,
    'fresh-terminal.json':'fresh-cpu16-once/terminal.json',
    'fresh-state.json':'fresh-cpu16-once/fresh-state.json',
    'step-readback.json':'fresh-cpu16-once/step-readback.json',
    'source-verified.json':'source-verified.json',
}
KINDS = {'raw','factors','structure','causal','conditional_action_search','fresh_state'}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def entry(files, revision):
    docs={name:json.loads(raw) for name,raw in files.items()}
    p=docs[PROOF]
    end=docs['join-terminal.json']
    fresh=docs['fresh-terminal.json']
    report=docs['fresh-state.json']
    steps=docs['step-readback.json']
    gate=docs['source-verified.json']
    assert revision==REV==p['reference_sha256']==gate['revision']
    assert p['case_acceptance_verified'] is True and p['revised_reference_applicability_verified'] is True
    assert p['unit']==end['unit']==fresh['unit']==gate['unit']==62
    assert p['database_sha256']==gate['database']['sha256']==fresh['database_sha256']==report['binding']['database_sha256']==DB
    assert end['status']==fresh['status']=='passed' and end['automatic_retry'] is fresh['automatic_retry'] is False
    assert end['receipt_sha256']==digest(files[PROOF]) and p['source_verified_sha256']==digest(files['source-verified.json'])
    assert p['terminal_sha256']==digest(files['fresh-terminal.json'])
    assert p['step_readback_sha256']==fresh['step_readback_sha256']==digest(files['step-readback.json'])
    assert p['reports']['fresh_state']['sha256']==fresh['result_sha256']==digest(files['fresh-state.json'])
    assert gate['ready_for_fresh_state_preflight'] and len(gate['members'])==5
    assert (p['archive'],p['reports'].keys())==(gate['references']['archive.tar.gz'],KINDS)
    assert p['archive_readback_sha256']==gate['references']['archive-readback.json']['sha256']
    assert p['ci_review']==gate['references']['historical-ci-review.json'] and p['ci_review']['sha256']==report['binding']['prior_ci_review_sha256']
    assert p['activation_charge_receipt']==gate['references']['activation-charges.json']
    assert all(p['reports'][k]==gate['references'][k+'.json'] for k in KINDS-{'fresh_state'})
    assert p['cases']==1 and (p['states'],p['events'],p['rows'])==(81951,375,48000)
    assert p['case']==[3407,'testoutput_CAV_data_2022-03-21-09-35-07_7',0]
    assert steps['completed']=={k:p[k] for k in ('states','events','predictions')}
    assert set(steps['by_rank'])=={str(i) for i in range(16)}
    assert set(steps['log_sha256'])=={f'rank-{i}.jsonl' for i in range(16)}
    ex=report['parallel_execution']
    assert len({r['pid'] for r in ex['shards']})==ex['workers_used']==ex['workers']==fresh['workers']==16
    assert all(steps['by_rank'][str(s['rank'])]['pid']==s['pid'] for s in ex['shards'])
    assert report['result']['stored_states_and_chosen_outputs_checked'] and report['result']['atol']==report['result']['rtol']==1e-8
    return dict(unit=62,mode='ssh216_historical_bitwise_ci_six_checks',host=HOST,
                database_sha256=DB,events=p['events'],factor_rows=p['rows'],
                proof='ssh216-join-readbacks/unit62/'+PROOF,sha256=digest(files[PROOF]))


def update(directory):
    assert socket.gethostname()==HOST and Path('/run/media/lbin/data').is_mount()
    oldraw=(directory/'prior.json').read_bytes()
    assert directory.name==digest(oldraw)
    old=json.loads(oldraw)
    ref=(BASE/'inputs/decision.json').read_bytes()
    assert digest(ref)==REV==old['reference_sha256'] and set(json.loads(ref)['units'])==set(range(81))
    by_unit={r['unit']:r for r in old['joined']}
    assert old['target_units']==81 and len(by_unit)==old['confirmed_units']==len(old['joined'])
    assert set(old['pending_ids'])==set(range(81))-by_unit.keys()
    assert all(sum(r[k] for r in by_unit.values())==old[k] for k in ('events','factor_rows'))
    for row in by_unit.values():
        h=row['sha256']
        assert len(h)==64 and int(h,16)>=0 and digest((directory/'previous-proofs'/h).read_bytes())==h
    result=entry({n:(BASE/path).read_bytes() for n,path in NAMES.items()},REV)
    if 62 in by_unit:
        assert by_unit[62]==result
    by_unit[62]=result
    assert len({r['database_sha256'] for r in by_unit.values()})==len(by_unit)
    new=dict(old,confirmed_units=len(by_unit),joined=[by_unit[k] for k in sorted(by_unit)],
             pending_ids=sorted(set(range(81))-by_unit.keys()),events=sum(r['events'] for r in by_unit.values()),
             factor_rows=sum(r['factor_rows'] for r in by_unit.values()))
    raw=(json.dumps(new,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    path=directory/'revised-coverage-index.json'
    with tempfile.NamedTemporaryFile(dir=directory) as f:
        f.write(raw);f.flush();os.fsync(f.fileno())
        try:os.link(f.name,path)
        except FileExistsError:assert path.read_bytes()==raw


if __name__=='__main__':
    update(Path(sys.argv[1]))
