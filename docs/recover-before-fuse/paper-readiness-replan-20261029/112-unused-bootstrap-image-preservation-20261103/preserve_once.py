"""Mac orchestration and opaque transfer only; hashing/OCI/release run on112.

Requires a concrete human grant. No default action and no automatic retry.
"""
from pathlib import Path
import argparse,datetime,json,os,shlex,shutil,subprocess

IMAGE='sha256:8762b7b32e1085ac05c9f70d8b6365780c7def12dd968a69449a4078e3197b84'
DEST=Path('/Volumes/Data/test/recover-before-fuse/112-unused-bootstrap-image-preservation-20261103')
PREP='/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/unused-bootstrap-image-preservation-preparation-20261103'
PINS={'remote_job.py':'e1af7467a0c2b5266578fa34d9cc6dd863d06611cb0a57b843728db7c4257473',
      'memory_verify.py':'078b5567d1a9b474229cec7bec779a5dd2a2947f1cc7702a386279459ae28166',
      'verify_saved_image_layers_offline_oci.py':'46b7f84a129f35980aff58bf565077e7a093225e489cdb7ee15e7db7d0fb34cf',
      'source-image.json':'ab4693e7ecf4b5e276de7ef0b2440d0188bbce02da55d96a77c84eeb69cf1cd3'}
BOOT=r'''
import sys,json,hashlib,runpy
from pathlib import Path
line=sys.stdin.buffer.readline(1024*1024+1);assert len(line)<=1024*1024 and line.endswith(b'\n')
p=json.loads(line);root=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/unused-bootstrap-image-preservation-preparation-20261103')
assert not any(x.is_symlink() for x in (root,*root.parents))
assert set(p['source_pins'])=={'remote_job.py','memory_verify.py','verify_saved_image_layers_offline_oci.py','source-image.json'}
for name,h in p['source_pins'].items():
 f=root/name;assert f.is_file() and not f.is_symlink() and hashlib.sha256(f.read_bytes()).hexdigest()==h
sys.path.insert(0,str(root));module=runpy.run_path(str(root/'remote_job.py'),run_name='approved_image_control')
module['main'](p)
'''

def authority(g):
    assert g['approved'] is True and g['scope']=='unused_bootstrap_image_preserve_verify_release_once'
    assert g['image_id']==IMAGE and g['source_host']=='lbin@10.100.35.112'
    assert g['destination']==str(DEST) and type(g['maximum_export_attempts']) is int and g['maximum_export_attempts']==1
    assert type(g['allow_source_image_release']) is bool and g['automatic_retry'] is False
    assert g['Mac_hash_or_verification_allowed'] is False

def ordinary(p):
    p=Path(p)
    assert not any(q.is_symlink() for q in (p,*p.parents))
    return p

def metadata(p):
    s=ordinary(p).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

def sync_directory():
    fd=os.open(DEST,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def write_record(name,value):
    with (DEST/name).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    sync_directory()

def save(state):
    tmp=DEST/'state.json.tmp'
    with tmp.open('w') as f:
        json.dump(state,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(DEST/'state.json')
    sync_directory()

def command():return ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','lbin@10.100.35.112','python3 -B -c '+shlex.quote(BOOT)]

def request(g,mode,**extra):return dict(authorization=g,mode=mode,source_pins=PINS,**extra)

def remote_json(g,mode,**extra):
    r=subprocess.run(command(),input=(json.dumps(request(g,mode,**extra))+'\n').encode(),capture_output=True)
    assert r.returncode==0,r.stderr.decode(errors='replace')
    return json.loads(r.stdout)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--authorization',type=Path,required=True)
    modes=ap.add_mutually_exclusive_group();modes.add_argument('--resume-verification',action='store_true');modes.add_argument('--release-only',action='store_true')
    a=ap.parse_args();assert not __import__('sys').flags.optimize
    grant=json.loads(a.authorization.read_bytes());authority(grant)
    assert set(PINS)=={'remote_job.py','memory_verify.py','verify_saved_image_layers_offline_oci.py','source-image.json'}
    ordinary(DEST)
    archive=DEST/'docker-image.tar.gz'
    if a.resume_verification or a.release_only:
        state=json.loads((DEST/'state.json').read_bytes())
        allowed={'backup_verified_source_retained'} if a.release_only else {'verification_capacity_wait'}
        assert state['stage'] in allowed,'Do not retry failed export, verification or release'
        assert state['image_id']==IMAGE and state['destination']==str(DEST)
    else:
        assert not DEST.exists(),'Existing attempt must be preserved, never automatically retried'
        assert ordinary(DEST.parent).is_dir()
        assert shutil.disk_usage(DEST.parent).free>40*1024**3
        DEST.mkdir(mode=0o700)
        state=dict(at=datetime.datetime.now().astimezone().isoformat(),image_id=IMAGE,
                   destination=str(DEST),stage='export_requested',automatic_retry=False)
        save(state)
        try:
            with (DEST/'docker-image.tar.gz.part').open('xb') as out,(DEST/'export.stderr.log').open('xb') as err:
                r=subprocess.run(command(),input=(json.dumps(request(grant,'export'))+'\n').encode(),stdout=out,stderr=err)
                out.flush();os.fsync(out.fileno())
            assert r.returncode==0,'Export failed: preserve partial archive, no automatic retry'
            receipt=remote_json(grant,'read_export')
            partial=DEST/'docker-image.tar.gz.part'
            assert receipt['image_id']==IMAGE and partial.stat().st_size==receipt['bytes']
            partial.rename(archive);archive.chmod(0o400)
            with archive.open('rb') as durable:os.fsync(durable.fileno())
            sync_directory();write_record('export-result.json',receipt)
            state.update(stage='export_finished_verification_pending',export=receipt);save(state)
        except BaseException as e:
            state.update(stage='export_failed_preserved',error=repr(e));save(state);raise
    receipt=state['export']
    if not a.release_only:
        before=metadata(archive)
        try:
            with (DEST/'verify.stderr.log').open('ab') as err:
                child=subprocess.Popen(command(),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err)
                child.stdin.write((json.dumps(request(grant,'verify',archive_bytes=receipt['bytes'],archive_sha256=receipt['sha256']))+'\n').encode());child.stdin.flush()
                ready=json.loads(child.stdout.readline())
                if not ready['ready']:
                    child.stdin.close();assert child.wait()==0
                    state.update(stage='verification_capacity_wait',resource_observation=ready);save(state)
                    print(json.dumps(dict(held=True,stage=state['stage'],source_image_retained=True)));return
                with archive.open('rb') as source:
                    while chunk:=source.read(4*1024**2):child.stdin.write(chunk)
                child.stdin.close();raw=child.stdout.read();assert child.wait()==0
            after=metadata(archive);assert before==after
            proof=json.loads(raw);assert proof['archive_bytes']==receipt['bytes'] and proof['archive_sha256']==receipt['sha256']
            assert proof['all_layer_diff_ids_verified'] and proof['raw_OCI_blob_digests_verified']
            write_record('verified-OCI-and-member-readback.json',proof)
            state.update(stage='backup_verified_source_retained',verified_saved_stat=after);save(state)
        except BaseException as e:
            state.update(stage='verification_failed_preserved',error=repr(e));save(state);raise
    if grant['allow_source_image_release']:
        assert metadata(archive)==state['verified_saved_stat']
        saved=dict(path=str(archive),bytes=archive.stat().st_size,before=state['verified_saved_stat'],after=metadata(archive))
        try:
            state['stage']='release_requested';save(state)
            result=remote_json(grant,'release',saved_transport=saved)
            assert result['exit']==0 and result['only_requested_image_removed'] and result['protected_images_retained']
            write_record('release-result.json',result)
            state.update(stage='backup_verified_requested_source_image_released',release=result);save(state)
        except BaseException as e:
            state.update(stage='release_failed_preserved',error=repr(e));save(state);raise
    print(json.dumps(dict(stage=state['stage'],image_id=IMAGE,archive=str(archive),
                         archive_sha256=receipt['sha256'],Mac_hash_or_OCI_work=False)))

if __name__=='__main__':main()
