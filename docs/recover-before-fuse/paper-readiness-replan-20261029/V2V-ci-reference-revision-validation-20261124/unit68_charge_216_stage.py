"""Stage the registered unit 68 archive and its charge checker on host 216."""
from pathlib import Path
import json
import subprocess

from join_216_stage import SSH, put, stream_archive
from prepare_control_census import ClearML,ROOT,digest,metadata_for,encoded,save_once

REMOTE='/run/media/lbin/data/recover-before-fuse/V2V-unit68-charge-20261127'
FOLDER=ROOT/'unit68-charge-216'
SPEC=ROOT/'resumed-activation-inputs/unit68.json'


def archive():
    c=ClearML()
    spec=json.loads(SPEC.read_bytes())
    ref=spec['archive']
    job=c.get_task(ref['task'])
    assert job['status']=='completed'
    a=metadata_for(job,ref['key'])
    assert (a['hash'],a['content_size'])==(ref['sha256'],ref['bytes'])
    for interval in spec['intervals']:
        r=interval['source_receipt'];m=metadata_for(c.get_task(r['task']),r['key'])
        assert (m['hash'],m['content_size'])==(r['sha256'],r['bytes'])
    subprocess.run([*SSH,f'mountpoint -q /run/media/lbin/data && umask 077 && mkdir -p {REMOTE}/inputs {REMOTE}/cache {REMOTE}/result/steps'],check=True)
    put('download.py',(FOLDER/'download.py').read_bytes(),remote_root=REMOTE)
    # When the worker-side files endpoint is inaccessible, relay the same pinned bytes.
    result=subprocess.run([*SSH,f'python3 {REMOTE}/inputs/download.py'],input=encoded(dict(url=a['uri'],archive=ref,auth=c.authorization)))
    if result.returncode:
        stream_archive(c,a,'production.tar.gz',ref,remote_root=REMOTE)


def stage_program():
    import ast
    import base64
    import gzip
    from prepare_charge_quartet import build
    from prepare_a100_5_23_32_35 import assignment
    from start_revised_structure_causal import replace_once
    spec=json.loads(SPEC.read_bytes())
    src=build()
    items=ast.literal_eval(ast.parse(assignment(src,'FILES')).body[0].value)
    files={}
    for name in ('parallel_activation_charges.py','replay_activation_charges.py','scan_ci_state_charges.py','charge_rank_steps.py','charge_branch_cache.py'):
        pin,data=items[name];body=gzip.decompress(base64.b64decode(data,validate=True));assert digest(body)==pin
        if name=='parallel_activation_charges.py':
            body=replace_once(body.decode(),'dir=path.parent',"dir=Path('/clearml_agent_cache')").encode()
        files[name]=body
    for row in spec['intervals']:
        name=row['forest_path'];files[name]=(SPEC.parent/name).read_bytes();assert digest(files[name])==row['forest_sha256']
    # Reuse the exact full-row materialization and SQLite connection setup used on 216 for 77.
    src=(ROOT/'unit77_revision_216.py').read_text()
    fields=src[src.index('INPUT = '):src.index('def charge_init(')]
    fields=fields[:fields.index("    package=Path('/prior-roundoff/runtime.zip')")]+"""    write('index-readback.json',dict(database_sha256=PIN,auxiliary_sha256=sha(INDEX)))


"""+fields[fields.index('def indexed('):]
    fields=replace_once(fields,"'unit77.json'","'unit68.json'")
    fields=replace_once(fields,'46522a16769a2f55ecbccfc20dbc2aaea97e7c1ac4064c8b28b948fb9c15489d',spec['database_sha256'])
    files['charge68_index.py']=('from contextlib import closing\nfrom pathlib import Path\nimport os, sqlite3, json, hashlib\n'+fields).encode()
    files['unit68.json']=SPEC.read_bytes()
    for name in ('download.py','charge68.py','launch.py'):files[name]=(FOLDER/name).read_bytes()
    for name,body in files.items():
        if name.endswith('.py'):compile(body,name,'exec')
        put(name,body,remote_root=REMOTE)
    manifest=encoded(dict(unit=68,host='lbin-LEGION-REN7000K-26IOB',workers=8,source_quartet_sha256=digest(build().encode()),archive=spec['archive'],
                          files={k:digest(v) for k,v in files.items()}))
    put('stage.json',manifest,remote_root=REMOTE)
    save_once(FOLDER/'stage.json',manifest)


def start():
    service='rbf-v2v-unit68-charge8-20261127.service'
    expected=digest((FOLDER/'stage.json').read_bytes())
    command=f"""set -eu
cd {REMOTE}
test -e inputs/production.tar.gz
test "$(sha256sum inputs/stage.json | cut -d' ' -f1)" = {expected}
test "$(hostname)" = lbin-LEGION-REN7000K-26IOB
if test "$(systemctl --user show {service} -p LoadState --value)" = not-found; then
    test ! -e result/unit68-activation-charges.json
    systemd-run --user --unit={service} --working-directory={REMOTE} --property=Restart=no --property=RemainAfterExit=yes --property=CPUQuota=800% --property=Nice=5 --property=StandardOutput=append:{REMOTE}/charge.log --property=StandardError=inherit /usr/bin/python3 -Bu inputs/launch.py
fi
systemctl --user show {service} -p LoadState -p ActiveState -p SubState -p Restart -p ExecMainStatus
"""
    subprocess.run([*SSH,command],check=True)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('phase',choices=['archive','stage','start'])
    {'archive':archive,'stage':stage_program,'start':start}[ap.parse_args().phase]()
