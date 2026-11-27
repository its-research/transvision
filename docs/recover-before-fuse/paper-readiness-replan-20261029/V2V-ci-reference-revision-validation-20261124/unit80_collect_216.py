"""Collect the sealed unit 80 receipt from 216 and publish its verified coverage."""
import json
import shlex
import subprocess

from collect_revised_unit_receipts import FLAGS
from join_216_collect import RESULTS, publish
from join_216_stage import SSH
from pathlib import PurePosixPath
from prepare_control_census import ROOT, digest, save_once

BASE = PurePosixPath('/run/media/lbin/data/recover-before-fuse/V2V-unit80-acceptance-20261127')
PIN = 'cfcaa564cf147a1015cc41c6e42d8a03037cc37e69ad4a9c764a44ea1db4e950'
REV = 'ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'

FOLDER = RESULTS/'unit80'
PROOF = 'unit80-revised-six-check-join.json'
REFERENCE = '60ee7917884205077647f306eb37ec5e259d8e048dba8b7900faba668fe144c3'


def read(path):
    return json.loads(path.read_bytes())


def make_entry(folder, revision):
    terminal = read(folder/'join-terminal.json')
    proof = read(folder/PROOF)
    source = read(folder/'source-verified.json')
    fresh = read(folder/'fresh-terminal.json')
    assert terminal['status']==fresh['status']=='passed'
    assert terminal['receipt_sha256']==digest((folder/PROOF).read_bytes())
    assert (proof['unit'],proof['reference_sha256'],proof['database_sha256'])==(80,revision,PIN)
    assert revision==REV and proof['case_acceptance_verified'] and proof['revised_reference_applicability_verified']
    assert proof['archive']==source['archive'] and proof['archive']['sha256']==REFERENCE
    assert proof['source_verified_sha256']==digest((folder/'source-verified.json').read_bytes())
    assert (proof['states'],proof['events'],proof['rows'])==(80567,375,47936)
    assert set(proof['reports'])==set(FLAGS)
    assert proof['terminal_sha256']==digest((folder/'fresh-terminal.json').read_bytes())
    assert proof['reports']['fresh_state']['sha256']==fresh['result_sha256']
    assert proof['step_readback_sha256']==fresh['step_readback_sha256']
    assert proof['roundoff_report']==source['references']['roundoff-review.json']
    assert proof['roundoff_rank_reports']==[source['references'][f'roundoff-rank-{i}.json'] for i in range(8)]
    for kind in FLAGS.keys()-{'fresh_state'}:
        assert proof['reports'][kind]==source['references'][kind+'.json']
    return dict(unit=80,mode='ssh216_resumed_six_checks_and_reproduced_roundoff',
                host='lbin-LEGION-REN7000K-26IOB',database_sha256=PIN,events=375,factor_rows=47936,
                proof=str((FOLDER/PROOF).relative_to(ROOT)),sha256=terminal['receipt_sha256'])


def collect():
    FOLDER.mkdir(mode=0o700,parents=True,exist_ok=True)
    paths = {
        'join-terminal.json': BASE/'join-once/terminal.json',
        PROOF: BASE/'join-once'/PROOF,
        'source-verified.json': BASE/'source-verified.json',
        'fresh-terminal.json': BASE/'fresh-cpu4-once/terminal.json',
    }
    # The remote terminal SHA is checked before copying any result.
    command = ("python3 -B -c " + shlex.quote(
        "import hashlib,json,sys; from pathlib import Path; p=Path(sys.argv[1]); "
        "r=json.loads((p/'terminal.json').read_bytes()); assert r['status']=='passed'; "
        "assert hashlib.sha256((p/'unit80-revised-six-check-join.json').read_bytes()).hexdigest()==r['receipt_sha256']"
    ) + ' ' + shlex.quote(str(BASE/'join-once')))
    subprocess.run([*SSH,command],check=True)
    for name,path in paths.items():
        raw = subprocess.check_output([*SSH,'cat '+shlex.quote(str(path))])
        assert 0<len(raw)<65536
        save_once(FOLDER/name,raw)
    entry=make_entry(FOLDER,REV)
    publish([entry],REV)
    index=read(ROOT/'revised-coverage-index.json')
    assert 80 not in index['pending_ids']
    assert next(row for row in index['joined'] if row['unit']==80)==entry
    assert read(FOLDER/'verified-entry.json')==entry
    print(json.dumps(dict(confirmed_units=index['confirmed_units'],target_units=index['target_units'],entry=entry)))


if __name__=='__main__':
    collect()
