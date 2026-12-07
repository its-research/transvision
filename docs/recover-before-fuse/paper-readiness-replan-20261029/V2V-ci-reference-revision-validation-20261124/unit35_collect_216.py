"""Read back unit 35's immutable reports on the index host and publish under the shared lock."""
import json
import shlex
import subprocess
from pathlib import Path

from join_216_collect import RESULTS, publish
from join_216_stage import SSH
from prepare_control_census import ROOT, digest, save_once
from unit35_216 import ARC, BASE, DB, DIR, REV, SOURCE_JOIN

FOLDER = RESULTS/'unit35'
PROOF = 'unit35-revised-six-check-join.json'
SOURCES = ROOT/'unit35-source-readback'
KINDS = {'raw','factors','structure','causal','conditional_action_search'}
FILES = {
    PROOF:'join-once/'+PROOF, 'join-terminal.json':'join-once/terminal.json',
    'source-verified.json':'source-verified.json','fresh-terminal.json':'fresh-cpu4-once/terminal.json',
    'step-readback.json':'fresh-cpu4-once/step-readback.json',
    'fresh-state.json':'fresh-cpu4-once/fresh-state.json',
    'roundoff-review.json':'result/unit35/roundoff-review.json','roundoff-terminal.json':'result/terminal.json',
    **{f'roundoff-rank-{i}.json':f'result/unit35/rank-{i}-result.json' for i in range(8)}
}


def read(path):
    return json.loads(path.read_bytes())


def make_entry(folder,revision):
    get=lambda name:read(folder/name)
    sha=lambda name:digest((folder/name).read_bytes())
    original=read(SOURCES/'source-join.json')
    assert digest((SOURCES/'source-join.json').read_bytes())==SOURCE_JOIN
    assert original['source_reconciliation_verified'] and set(original['independent_checks_verified'])==KINDS
    proof,source=get(PROOF),get('source-verified.json')
    fresh,join=get('fresh-terminal.json'),get('join-terminal.json')
    steps,report=get('step-readback.json'),get('fresh-state.json')
    roundoff=get('roundoff-review.json')
    refs=source['references']
    assert source['database']==original['database'] and source['ready_for_fresh_state_preflight'] is True
    assert (revision,proof['reference_sha256'],source['revision'])==(REV,)*3
    assert (proof['unit'],proof['case'],proof['database_sha256'])==(35,original['case'],DB)
    assert proof['archive']==source['archive']==original['production_archive'] and proof['archive']['sha256']==ARC
    assert proof['case_acceptance_verified'] is True and proof['revised_reference_applicability_verified'] is True
    assert (proof['states'],proof['events'],proof['rows'])==(88702,375,48000)
    assert join['status']==fresh['status']=='passed' and join['receipt_sha256']==sha(PROOF)
    assert fresh['database_sha256']==DB and fresh['automatic_retry'] is False and fresh['workers']==4
    assert proof['source_verified_sha256']==sha('source-verified.json') and proof['terminal_sha256']==sha('fresh-terminal.json')
    assert proof['step_readback_sha256']==fresh['step_readback_sha256']==sha('step-readback.json')
    assert proof['reports']['fresh_state']['sha256']==fresh['result_sha256']==sha('fresh-state.json')
    assert set(proof['reports'])==KINDS|{'fresh_state'}
    for kind in KINDS:
        ref=original['registered_receipts'][kind]
        assert proof['reports'][kind]==refs[kind+'.json']==ref
        assert digest((SOURCES/(kind+'.json')).read_bytes())==ref['sha256']
    assert refs['roundoff-review.json']==proof['roundoff_report']
    assert refs['roundoff-review.json']['sha256']==report['binding']['prior_ci_review_sha256']==sha('roundoff-review.json')
    assert roundoff['reference_sha']==revision and roundoff['prior_sha']==original['registered_receipts']['ci-review']['sha256']
    assert roundoff['database_sha256']==DB and roundoff['archive']==proof['archive']
    assert roundoff['within_registered_tolerance'] is True and roundoff['prior_nonbitwise_count_reproduced'] is True
    assert roundoff['tolerance']=={'atol':1e-8,'rtol':1e-8}
    programs=read(DIR/'program-pins.json')
    terminal=get('roundoff-terminal.json')
    assert terminal['launcher_sha']==programs['launch_roundoff_216.py'] and roundoff['program_sha']==programs['roundoff_216.py']
    assert terminal['stage_sha']==roundoff['stage_sha'] and terminal['units']==[dict(unit=35,sha256=sha('roundoff-review.json'),within_registered_tolerance=True)]
    ranks=[]
    for i in range(8):
        name=f'roundoff-rank-{i}.json'
        assert proof['roundoff_rank_reports'][i]==refs[name] and refs[name]['sha256']==roundoff['rank_receipts'][str(i)]==sha(name)
        rank=get(name)
        assert rank['rank']==i
        ranks.append(rank)
    assert len({rank['pid'] for rank in ranks})==8
    counts=roundoff['counts']
    assert counts=={key:sum(rank['counts'][key] for rank in ranks) for key in counts}
    assert (counts['histories'],counts['ci_steps'],counts['frozen_archive_nonbitwise'])==(24800,3107647,19128)
    assert all(counts[k]==0 for k in ('archive_outside_tolerance','intermediate_outside_tolerance','nonpositive_or_branch_disagreement'))
    assert report['binding']['reference_sha256']==revision and report['binding']['database_sha256']==DB
    assert report['binding']['entry_sha256']==programs['unit35_fresh_216.py']
    assert report['result']['atol']==report['result']['rtol']==1e-8
    assert set(steps['log_sha256'])=={f'rank-{i}.jsonl' for i in range(4)}
    for key in ('states','events','predictions'):
        assert steps['completed'][key]==report['result'][key]==proof[key]
    return dict(unit=35,mode='ssh216_resumed_six_checks_and_reproduced_roundoff',
                host='lbin-LEGION-REN7000K-26IOB',database_sha256=DB,events=375,factor_rows=48000,
                proof=str((FOLDER/PROOF).relative_to(ROOT)),sha256=sha(PROOF))


def collect():
    FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
    for name,path in FILES.items():
        raw=subprocess.check_output([*SSH,'cat '+shlex.quote(BASE+'/'+path)])
        assert 0<len(raw)<4*1024*1024
        save_once(FOLDER/name,raw)
    entry=make_entry(FOLDER,REV)
    publish([entry],REV)
    index=read(ROOT/'revised-coverage-index.json')
    assert next(r for r in index['joined'] if r['unit']==35)==read(FOLDER/'verified-entry.json')==entry
    assert 35 not in index['pending_ids']
    print(json.dumps(dict(confirmed=index['confirmed_units'],target=index['target_units'],entry=entry)),flush=True)


if __name__=='__main__':
    collect()
