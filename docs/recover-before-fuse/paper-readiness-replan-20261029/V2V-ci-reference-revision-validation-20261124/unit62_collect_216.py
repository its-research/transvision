"""Synchronize the verified unit 62 proof and the index calculated on 216."""
import fcntl
import importlib.util
import json
import os
import shlex
import subprocess
import tempfile

from prepare_control_census import ROOT, digest, encoded, save_once
from unit62_216 import BASE, DIR, REV, remote, transfer

spec=importlib.util.spec_from_file_location('unit62_seal',DIR/'seal.py')
seal=importlib.util.module_from_spec(spec)
spec.loader.exec_module(seal)
FOLDER=ROOT/'ssh216-join-readbacks/unit62'


def make_entry(folder,revision):
    files={k:(folder/k).read_bytes() for k in seal.NAMES}
    entry=seal.entry(files,revision)
    plan=json.loads((DIR/'source-plan.json').read_bytes())
    gate=json.loads(files['source-verified.json'])
    assert gate['references']==plan['registered'] and gate['database']==plan['database']
    assert gate['members']==sorted(r['member'] for r in plan['archive_members'].values())
    assert gate['archive']['sha256']==plan['registered']['archive.tar.gz']['sha256']
    fresh=json.loads(files['fresh-state.json'])
    binaries=json.loads((DIR/'entry-sha256.json').read_bytes())
    assert fresh['binding']['entry_sha256']==binaries['unit62_fresh_216.py']
    return entry


def stage_index(raw):
    old=json.loads(raw)
    path=BASE+'/coverage/'+digest(raw)
    proofs={'previous-proofs/'+r['sha256']:(ROOT/r['proof']).read_bytes() for r in old['joined']}
    transfer(dict(proofs,**{'prior.json':raw}),path)
    return path


def follow_on_host():
    """Finish the index snapshot on 216 even if the client later disconnects."""
    transfer({'seal.py':(DIR/'seal.py').read_bytes()},BASE+'/entry')
    reference=ROOT/'project-acceptance-reference.json'
    with reference.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        path=stage_index((ROOT/'revised-coverage-index.json').read_bytes())
    cmd=f"""set -eu
cd {BASE}
until test -s join-once/terminal.json; do
 systemctl --user is-active --quiet rbf-v2v-unit62-chain.service || exit 1
 sleep 30
done
exec /usr/bin/python3 -B entry/seal.py {path}"""
    unit='rbf-v2v-unit62-index-'+path.split('/')[-1][:12]
    invoke=f"systemd-run --user --unit={unit} --property=Type=exec --property=RemainAfterExit=yes --property=Restart=no /bin/bash -c "+shlex.quote(cmd)
    remote(f'if test "$(systemctl --user show {unit} -p LoadState --value)" = not-found; then {invoke}; fi')
    print('216 coverage follow-up',unit,flush=True)


def publish():
    transfer({'seal.py':(DIR/'seal.py').read_bytes()},BASE+'/entry')
    files={k:remote(f'cat {BASE}/{v}',stdout=subprocess.PIPE).stdout for k,v in seal.NAMES.items()}
    entry=seal.entry(files,REV)
    FOLDER.mkdir(parents=True,exist_ok=True)
    for k,v in files.items():
        save_once(FOLDER/k,v)
    assert make_entry(FOLDER,REV)==entry
    reference=ROOT/'project-acceptance-reference.json'
    assert digest(reference.read_bytes())==REV
    target=ROOT/'revised-coverage-index.json'
    with reference.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        raw=target.read_bytes()
        old=json.loads(raw)
        path=stage_index(raw)
        remote(f'python3 -B {BASE}/entry/seal.py {path}')
        updated=remote(f'cat {path}/revised-coverage-index.json',stdout=subprocess.PIPE).stdout
        new=json.loads(updated)
        assert new['confirmed_units']==old['confirmed_units']+int(62 in old['pending_ids'])
        assert new['pending_ids']==[n for n in old['pending_ids'] if n!=62]
        assert [r for r in new['joined'] if r['unit']!=62]==[r for r in old['joined'] if r['unit']!=62]
        assert [r for r in new['joined'] if r['unit']==62]==[entry]
        save_once(FOLDER/'verified-entry.json',encoded(entry))
        assert target.read_bytes()==raw
        if updated!=raw:
            with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as f:
                f.write(updated);f.flush();os.fsync(f.fileno())
            os.replace(f.name,target)
        print('verified',new['confirmed_units'],new['target_units'],new['events'],new['factor_rows'],entry['sha256'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('follow','publish'),default='publish',nargs='?')
    {'follow':follow_on_host,'publish':publish}[parser.parse_args().phase]()
