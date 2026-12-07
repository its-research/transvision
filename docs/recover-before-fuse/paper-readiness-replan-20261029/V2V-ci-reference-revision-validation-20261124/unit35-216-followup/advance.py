"""Advance one unit from a sealed roundoff receipt through the two independent checks."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parents[1]
SRC = BASE/'inputs'
ROUND = BASE/'result/unit35'
SOURCE_JOIN = '366b64dead4d2b8bd01a19a90958e12b3bfc8a63d9b06283c256e50f1d9fdffb'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(unit, field):
    return subprocess.check_output(['systemctl','--user','show',unit,'-p',field,'--value'],text=True).strip()


def seal_plan():
    pins = read(SRC/'program-pins.json')
    assert all(sha(SRC/name)==pin for name,pin in pins.items())
    plan = read(SRC/'plan-base.json')
    source = read(SRC/'source-join.json')
    assert sha(SRC/'source-join.json')==plan['source_join_sha256']==SOURCE_JOIN
    assert source['database']==plan['database'] and source['reference_sha256']==plan['revision']
    for kind in source['independent_checks_verified']:
        assert source['registered_receipts'][kind]==plan['registered'][kind+'.json']
    report = read(ROUND/'roundoff-review.json')
    terminal = read(BASE/'result/terminal.json')
    assert terminal['units']==[dict(unit=35,sha256=sha(ROUND/'roundoff-review.json'),within_registered_tolerance=True)]
    assert terminal['launcher_sha']==pins['launch_roundoff_216.py']
    assert report['stage_sha']==terminal['stage_sha']==sha(SRC/'stage.json')
    assert report['program_sha']==pins['roundoff_216.py']
    assert report['within_registered_tolerance'] and report['prior_nonbitwise_count_reproduced'],report['counts']
    assert report['unit']==35 and report['workers']==8 and report['prior_sha']==plan['registered']['historical-ci-review.json']['sha256']
    assert report['reference_sha']==plan['revision'] and report['tolerance']=={'atol':1e-8,'rtol':1e-8}
    assert report['database_sha256']==plan['database']['sha256'] and report['archive']==source['production_archive']
    files = {'roundoff-review.json': ROUND/'roundoff-review.json'}
    ranks = []
    for i in range(8):
        path = ROUND/f'rank-{i}-result.json'
        rank = read(path)
        assert rank['rank']==i and sha(path)==report['rank_receipts'][str(i)]
        ranks.append(rank)
        files[f'roundoff-rank-{i}.json'] = path
    counts = report['counts']
    assert len({r['pid'] for r in ranks})==8
    assert counts=={k:sum(r['counts'][k] for r in ranks) for k in counts}
    assert (counts['histories'],counts['ci_steps'],counts['frozen_archive_nonbitwise'])==(24800,3107647,19128)
    assert all(counts[k]==0 for k in ('archive_outside_tolerance','intermediate_outside_tolerance','nonpositive_or_branch_disagreement'))
    for name,path in files.items():
        dest = SRC/name
        if not dest.exists():
            os.link(path,dest)
        assert sha(dest)==sha(path)
        plan['registered'][name]=dict(task='ssh216:unit35-roundoff:'+terminal['units'][0]['sha256'],
                                      key=name,bytes=dest.stat().st_size,sha256=sha(dest))
    target=SRC/'source-plan.json'
    if target.exists():
        assert read(target)==plan
    else:
        with target.open('x') as out:
            json.dump(plan,out,sort_keys=True,indent=2)


def one_service(name,script):
    subprocess.run(['systemd-run','--user','--wait','--pipe','--unit='+name,'-p','Type=exec',
                    '-p','Restart=no','-p','MemoryAccounting=yes','/usr/bin/python3','-Bu',str(SRC/script)],check=True)


def main():
    assert __debug__ and sys.platform=='linux'
    while not (BASE/'result/terminal.json').exists():
        assert status('rbf-v2v-unit35-roundoff','ActiveState') in ('active','activating')
        time.sleep(30)
    seal_plan()
    if not (BASE/'source-verified.json').exists():
        subprocess.run(['/usr/bin/python3','-Bu',str(SRC/'verify_sources.py'),str(BASE)],check=True)
    for name,script,target in [('fresh-cpu4','unit35_fresh_216.py','fresh-cpu4-once'),
                               ('source-join','unit35_join_216.py','join-once')]:
        receipt=BASE/target/'terminal.json'
        if not receipt.exists():
            assert not receipt.parent.exists(), f'Existing unfinished attempt at {receipt.parent}'
            one_service('rbf-v2v-unit35-'+name,script)
        assert read(receipt)['status']=='passed',receipt


if __name__=='__main__':
    main()
