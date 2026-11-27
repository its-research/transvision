"""Transfer evidence and synchronize only the index produced on host 216."""
from hashlib import sha256
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

from join_216_stage import SSH
from prepare_control_census import ROOT,encoded,save_once

F=ROOT/'unit68-revised-216'
REMOTE='/run/media/lbin/data/recover-before-fuse/V2V-unit68-revised-acceptance-20261127'
SERVICE='rbf-v2v-unit68-revised-ci8-20261127.service'
OLD='5a7c9d868e54432785b4591dc56f6cf3'
HIST=ROOT.parent/'V2V-clearml-readbacks-20261124'/OLD
REV='ecf0af988ac77bc7d200d4e47b3d7e02bd676bbc911ea5f4a4b3aa8ffcc6cc10'


def pin(raw):return sha256(raw).hexdigest()


def remote(command,**kwargs):
    return subprocess.run([*SSH,command],check=True,**kwargs)


def transfer(files,directory):
    assert all(not Path(k).is_absolute() and '..' not in Path(k).parts for k in files)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as stream:
        for name,raw in files.items():
            info=tarfile.TarInfo(name);info.size=len(raw);info.mode=0o600
            stream.addfile(info,io.BytesIO(raw))
    # Publish each complete file without replacing a previous registration.
    code="""from pathlib import Path
import os,sys,tarfile,tempfile
root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as tar:
 for m in tar:
  p=Path(m.name); assert m.isfile() and not p.is_absolute() and '..' not in p.parts and m.size<20000000
  data=tar.extractfile(m).read();assert len(data)==m.size
  dest=root/p;dest.parent.mkdir(parents=True,exist_ok=True)
  with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
   f.write(data);f.flush()
   try:os.link(f.name,dest)
   except FileExistsError:assert dest.read_bytes()==data
"""
    remote('mountpoint -q /run/media/lbin/data && python3 -c '+shlex.quote(code)+' '+shlex.quote(directory),input=buf.getvalue())


def start():
    files={n:(F/n).read_bytes() for n in ('launch.py','review.py')}
    files.update({n:(ROOT/n).read_bytes() for n in ('roundoff_216.py','resumed_ci_case.py','compare_retired_prefix_lookup.py')})
    files['decision.json']=(ROOT/'project-acceptance-reference.json').read_bytes()
    assert pin(files['decision.json'])==REV
    stage=encoded(dict(unit=68,files={k:pin(v) for k,v in files.items()},charge_stage_sha256=pin((ROOT/'unit68-charge-216/stage.json').read_bytes())))
    files['stage.json']=stage
    transfer(files,REMOTE+'/inputs')
    save_once(F/'stage.json',stage)
    remote(f"""set -eu
cd {REMOTE}
umask 077
mkdir -p result work
test "$(hostname)" = lbin-LEGION-REN7000K-26IOB
test "$(sha256sum inputs/stage.json | cut -d' ' -f1)" = {pin(stage)}
if test "$(systemctl --user show {SERVICE} -p LoadState --value)" = not-found; then
 test ! -e result/unit68-ci-review.json
 systemd-run --user --unit={SERVICE} --working-directory={REMOTE} --property=Restart=no --property=RemainAfterExit=yes --property=CPUQuota=800% --property=Nice=5 --property=StandardOutput=append:{REMOTE}/review.log --property=StandardError=inherit /usr/bin/python3 -Bu inputs/launch.py
fi
systemctl --user show {SERVICE} -p SubState -p Result -p ExecMainStatus""")



def history():
    from prepare_control_census import ClearML
    from collect_revised_unit_receipts import FLAGS
    names={'verify_history.py':(F/'verify_history.py').read_bytes(),'six-check-flags.json':encoded(FLAGS),
           'registered-join-readback.json':(HIST/'registered-join-readback.json').read_bytes()}
    transfer(names,REMOTE+'/inputs')
    remote(f'python3 -B {REMOTE}/inputs/verify_history.py',input=ClearML().authorization.encode())


def seal():
    transfer({'seal68.py':(F/'seal68.py').read_bytes()},REMOTE+'/inputs')
    remote(f'python3 -B {REMOTE}/inputs/seal68.py')


def make_entry(folder,revision):
    import importlib.util
    assert revision==REV
    spec=importlib.util.spec_from_file_location('v2v_u68_receipt',F/'seal68.py')
    verifier=importlib.util.module_from_spec(spec);spec.loader.exec_module(verifier)
    return verifier.entry(folder)


def publish():
    import fcntl
    import os
    import tempfile
    rdir=ROOT/'ssh216-join-readbacks/unit68'
    payload=remote(f'tar -C {REMOTE}/sealed -czf - .',stdout=subprocess.PIPE).stdout
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);names=set()
        with tarfile.open(fileobj=io.BytesIO(payload),mode='r:gz') as tar:
            for m in tar:
                p=Path(m.name);assert not p.is_absolute() and '..' not in p.parts
                if m.isdir():continue
                assert m.isfile() and m.size<4*1024**2 and str(p) not in names and len(names)<110
                names.add(str(p));dest=folder/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(tar.extractfile(m).read())
        entry=make_entry(folder,REV)
        proof=json.loads((folder/'unit68-revised-six-check-join.json').read_bytes())
        assert names==set(proof['files'])|{'unit68-revised-six-check-join.json','verified-entry.json'}
        assert json.loads((folder/'verified-entry.json').read_bytes())==entry
        for name in sorted(names-{'verified-entry.json'}):
            dest=rdir/name;dest.parent.mkdir(parents=True,exist_ok=True);save_once(dest,(folder/name).read_bytes())
    ref=ROOT/'project-acceptance-reference.json'
    with ref.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=ROOT/'revised-coverage-index.json'
        raw=target.read_bytes();old=json.loads(raw)
        assert pin(ref.read_bytes())==REV and make_entry(rdir,REV)==entry
        transfer_files={'prior.json':raw}
        for e in old['joined']:transfer_files['previous-proofs/'+e['sha256']]=(ROOT/e['proof']).read_bytes()
        d=REMOTE+'/coverage/'+pin(raw)
        transfer(transfer_files,d)
        remote(f'python3 -B {REMOTE}/inputs/seal68.py {d}')
        updated=remote(f'cat {d}/revised-coverage-index.json',stdout=subprocess.PIPE).stdout
        new=json.loads(updated)
        assert [r for r in new['joined'] if r['unit']!=68]==[r for r in old['joined'] if r['unit']!=68]
        assert [r for r in new['joined'] if r['unit']==68]==[entry] and 68 not in new['pending_ids']
        assert set(old['pending_ids'])-{68}==set(new['pending_ids'])
        assert target.read_bytes()==raw
        save_once(rdir/'verified-entry.json',encoded(entry))
        if raw!=updated:
            with tempfile.NamedTemporaryFile(dir=ROOT,delete=False) as f:
                f.write(updated);f.flush();os.fsync(f.fileno())
            os.replace(f.name,target)
        assert target.read_bytes()==updated
    print('synchronized',new['confirmed_units'],new['target_units'],new['events'],new['factor_rows'],entry['sha256'],flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['start','history','seal','publish'])
    {'start':start,'history':history,'seal':seal,'publish':publish}[p.parse_args().phase]()
