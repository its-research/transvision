"""Repair a never-started index container's mount layout, preserving its failure."""
from pathlib import Path
import argparse
import copy
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

R = Path('/home/lbin/rbf-teacher1337-full-acceptance-20261110')
BASE = Path('/Volumes/Data/test/recover-before-fuse')
P = BASE / 'local-workspace/transvision/docs/recover-before-fuse/paper-readiness-replan-20261029'
FAILED = 'bd4f282e18d98410dfef53f2c771277ca8a4b12d9123bed4731d155f83b68aa7'
IMAGE = 'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'
ENTRY_SHA = '5640da37cd281b81840d63d312d068199e23e3b7c913badaad7aa8b8192c65d2'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value,indent=2)+'\n').encode()


def save(path,value):
    with path.open('xb') as stream:
        stream.write(encoded(value))


def inspect(cid):
    return json.loads(subprocess.check_output(['docker','inspect',cid]))[0]


def command(plan,name,args):
    result=['docker','run','--name',name,'--restart=no','--pull=never','--network=none',
            '--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--user=1000:1000']
    for m in plan['mounts']:
        assert ',' not in m['source'] and ',' not in m['destination']
        result+=['--mount','type=bind,source='+m['source']+',target='+m['destination']+(',readonly' if m['readonly'] else '')]
    return result+['--entrypoint','python3',IMAGE,*args]


def main():
    assert sys.platform=='linux' and not sys.flags.optimize
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','launch']);args=ap.parse_args()
    failed=inspect(FAILED)
    assert failed['State']['Status']=='created' and failed['State']['Pid']==0
    assert failed['State']['StartedAt']=='0001-01-01T00:00:00Z'
    assert failed['State']['ExitCode']==128 and 'read-only file system' in failed['State']['Error']
    assert sha(R/'join0094_cache8_index24.py')==ENTRY_SHA
    output=R/'index24-output'
    if args.mode=='prepare':
        assert not list(output.iterdir())
        old=Path('/home/lbin/rbf0094-index24-preparation-20261109/mirror')
        new=R/'index-readonly-mount-layout-20261110'
        backup=R/'index-mount-layout-before-correction-20261110';backup.mkdir()
        save(backup/'never-started-container-state.json',dict(container_id=FAILED,state=failed['State']))
        files={p.relative_to(old).as_posix():p for p in old.rglob('*') if p.is_file()}
        assert len(files)==59 and sum(p.stat().st_size for p in files.values())==783049
        assert not any(p.is_symlink() for p in old.rglob('*'))
        def state(p):
            s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
        before={n:dict(state=state(p),sha256=sha(p)) for n,p in files.items()}
        assert shutil.disk_usage(R).free > 8*1024**3+32*1024**2+2*783049+1024**2
        shutil.copytree(old,new)
        for name in ['0094-index-join-on112-20261110','0010-composite-index-join-on112-20261110','0008-clearml-index-join-on112-20261110']:
            (new/P.relative_to(BASE)/name).mkdir(exist_ok=False)
        assert all(sha(new/n)==v['sha256'] for n,v in before.items())
        assert {n:dict(state=state(p),sha256=sha(p)) for n,p in files.items()}==before
        names=['0094-index24-mount-plan.json','0010-index25-mount-plan.json','0008-index26-mount-plan.json',
               '0010-index25-preparation.json','0008-index26-preparation.json','prepare_0008_index.py']
        raw={n:(R/n).read_bytes() for n in names}
        for n,v in raw.items():
            with (backup/n).open('xb') as stream:stream.write(v)
        new_raw=dict(raw)
        for name in names[:3]:
            plan=json.loads(raw[name]);original=copy.deepcopy(plan)
            row=[m for m in plan['mounts'] if m['destination']==str(BASE)]
            assert len(row)==1 and row[0]['source']==str(old) and row[0]['readonly'] is True
            row[0]['source']=str(new)
            reverse=copy.deepcopy(plan);next(m for m in reverse['mounts'] if m['destination']==str(BASE))['source']=str(old)
            assert reverse==original
            new_raw[name]=encoded(plan)
        for count,sequence in [(25,'0010'),(26,'0008')]:
            name=f'{sequence}-index{count}-preparation.json';prep=json.loads(raw[name])
            prep['mount_plan_SHA256']=hashlib.sha256(new_raw[f'{sequence}-index{count}-mount-plan.json']).hexdigest()
            prep['mount_layout_correction']=str(R/'0094-index24-mount-layout-correction.json')
            new_raw[name]=encoded(prep)
        old_pin=hashlib.sha256(raw['0010-index25-mount-plan.json']).hexdigest()
        new_pin=hashlib.sha256(new_raw['0010-index25-mount-plan.json']).hexdigest()
        text=raw['prepare_0008_index.py'].decode();assert text.count(old_pin)==1
        new_raw['prepare_0008_index.py']=text.replace(old_pin,new_pin).encode()
        compile(new_raw['prepare_0008_index.py'],'prepare_0008_index.py','exec')
        for n,v in new_raw.items():
            assert (R/n).read_bytes()==raw[n]
            (R/n).write_bytes(v)
        proof=dict(at=datetime.datetime.now().astimezone().isoformat(),failed_container=FAILED,
                   original_container_never_started=True,failed_container_and_output_directory_preserved=True,
                   original_mirror=str(old),new_readonly_mirror=str(new),copied_files=before,
                   all59_files_full_SHA_equal=True,old_mirror_metadata_and_bytes_unchanged=True,
                   only_base_readonly_mirror_source_changed=True,only_new_index_output_writable=True,
                   before_SHA256={n:hashlib.sha256(v).hexdigest() for n,v in raw.items()},
                   after_SHA256={n:hashlib.sha256(v).hexdigest() for n,v in new_raw.items()},
                   original_audit_and_join_entry_unchanged=True,numerical_execution=False)
        save(R/'0094-index24-mount-layout-correction.json',proof)
        plan=json.loads(new_raw['0094-index24-mount-plan.json'])
        code="from pathlib import Path;import sys,json;P=Path("+repr(str(P))+");sys.path.insert(0,str(P));import join_collected_teacher1337_receipt as j;v=j.checked_prior(P/'0040-index-join-on112-20261106/original1337-twentythree-targets-twentythree-factors-current-source-join-20261106.json','7f4c2aa0f6c9833c76a5922b7a9d0c581102b6fc86a50031a3a092b4ec8d7eb7');assert v['full_scoped_qualified_sequences']==23;f=P/'0094-index-join-on112-20261110/mount-layout-probe.json';f.open('x').write(json.dumps({'original_checked_prior_passed':True,'qualified_sequences':23,'new_output_writable':True,'numerical_execution':False})+'\\n')"
        name='rbf0094-index24-mount-layout-check-20261110'
        result=subprocess.run(command(plan,name,['-c',code]),capture_output=True,text=True)
        actual=inspect(name)
        save(R/'0094-index24-layout-probe.json',dict(container_id=actual['Id'],state=actual['State'],actual_client_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr))
        assert result.returncode==0 and actual['State']['ExitCode']==0 and not actual['State']['OOMKilled'],result.stderr
        print(json.dumps(dict(mount_layout_verified=True,original23_rechecked=True,all59_mirror_SHA_passed=True,actual_probe_exit_code=0)))
        return
    probe=json.loads((R/'0094-index24-layout-probe.json').read_bytes())
    assert probe['actual_client_exit_code']==0 and probe['state']['ExitCode']==0
    assert not (R/'0094-index24-actual-launch.json').exists()
    plan=json.loads((R/'0094-index24-mount-plan.json').read_bytes())
    correction=json.loads((R/'0094-index24-mount-layout-correction.json').read_bytes())
    assert correction['after_SHA256']['0094-index24-mount-plan.json']==sha(R/'0094-index24-mount-plan.json')
    old_launch=json.loads((R/'0094-index24-launch-once.json').read_bytes())
    pins=old_launch['admission']['proof_SHA256']
    paths=dict(source7=Path('/home/lbin/rbf0094-cache8-collection-20261110/source7-once/complete-source-seven.json'),
               collection=Path('/home/lbin/rbf0094-cache8-collection-20261110/final-collection-on112-once/first0094-complete-source-target-factor-readback.json'),
               external=Path('/home/lbin/rbf0094-cache8-collection-20261110/external-preservation-once/saved-external-full-SHA-proof.json'),client=R/'source-client-closure.json')
    assert {n:sha(p) for n,p in paths.items()}==pins
    assert shutil.disk_usage(R).free>8*1024**3+32*1024**2
    for name in ['0094-index24-mount-layout-correction.json','0094-index24-layout-probe.json']:
        shutil.copyfile(R/name,output/name)
    argv=[plan['entry']]
    for n,pin in pins.items():argv+=['--'+n+'-SHA256',pin]
    cmd=command(plan,'rbf0094-cache8-index24-mountfix-20261110',argv);cmd.insert(2,'--detach')
    save(R/'0094-index24-mountfix-launch-once.json',dict(command=cmd,proof_SHA256=pins,failed_container_preserved=FAILED,numerical_reexecution=False))
    result=subprocess.run(cmd,capture_output=True,text=True)
    save(R/'0094-index24-mountfix-docker-create.json',dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr))
    assert result.returncode==0,result.stderr
    cid=result.stdout.strip();actual=inspect(cid)
    save(R/'0094-index24-actual-launch.json',dict(at=datetime.datetime.now().astimezone().isoformat(),container_id=cid,state=actual['State'],mount_layout_correction=str(R/'0094-index24-mount-layout-correction.json'),old_failed_container_preserved=FAILED))
    shutil.copyfile(R/'0094-index24-mountfix-launch-once.json',output/'0094-index24-mountfix-launch-once.json')
    print(json.dumps(dict(container_id=cid,state=actual['State'],original_audit_and_join_entry_unchanged=True)))


if __name__=='__main__':main()
