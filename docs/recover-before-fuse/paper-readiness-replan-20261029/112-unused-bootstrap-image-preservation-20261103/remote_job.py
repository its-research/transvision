"""Approved-once image preservation controls. Importing never performs actions."""
from pathlib import Path
import datetime,gzip,hashlib,json,os,shutil,subprocess,sys

IMAGE='sha256:8762b7b32e1085ac05c9f70d8b6365780c7def12dd968a69449a4078e3197b84'
TAG='resilient-v2x-bootstrap:2.5.7'
DEST='/Volumes/Data/test/recover-before-fuse/112-unused-bootstrap-image-preservation-20261103'
ROOT=Path('/home/lbin/rbf-approved-V2V-unit6-control-preparation-20261101/unused-bootstrap-image-preservation-execution-20261103')
PROTECTED={'sha256:85525aefed5d9a5d5f6d72d7853f1a9ba3744206c889c767a8dfac8202c1d2ab',
           'sha256:e5b249d993f9675971b328152aab4e1023930f3480a80dd9cfd6e9620b208bfb'}
IDENTITY=('Id','RepoTags','RepoDigests','Size','Os','Architecture','RootFS')
LIMIT=32*1024**3

def authority(g):
    assert g['approved'] is True and g['scope']=='unused_bootstrap_image_preserve_verify_release_once'
    assert g['image_id']==IMAGE and g['source_host']=='lbin@10.100.35.112'
    assert g['destination']==DEST and type(g['maximum_export_attempts']) is int and g['maximum_export_attempts']==1
    assert type(g['allow_source_image_release']) is bool and g['automatic_retry'] is False
    assert g['Mac_hash_or_verification_allowed'] is False

def ordinary(p):
    p=Path(p)
    assert not any(q.is_symlink() for q in (p,*p.parents))
    return p

def save(name,value):
    with ordinary(ROOT/name).open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    fd=os.open(ROOT,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def read(name):return json.loads(ordinary(ROOT/name).read_bytes())

def inspect_image():
    result={}
    for field in IDENTITY:
        result[field]=json.loads(subprocess.check_output(
            ['docker','image','inspect','--format','{{json .'+field+'}}',IMAGE],text=True))
    refs=subprocess.check_output(['docker','ps','-a','--filter','ancestor='+IMAGE,
                                  '--format','{{.ID}}'],text=True).splitlines()
    result['container_references']=refs
    return result

def source_guard(observed,expected):
    assert observed['Id']==IMAGE and observed['RepoTags']==[TAG] and not observed['container_references']
    assert all(observed[k]==expected[k] for k in IDENTITY)

class HashedOutput:
    def __init__(self,stream,limit=LIMIT):self.stream=stream;self.limit=limit;self.count=0;self.sha=hashlib.sha256()
    def write(self,data):
        if self.count+len(data)>self.limit:raise ValueError('export byte ceiling exceeded')
        n=self.stream.write(data)
        if n!=len(data):raise OSError('short export transport write')
        self.count+=n;self.sha.update(data);return n
    def flush(self):self.stream.flush()

def release_guard(g,export,proof,observed,expected,saved):
    authority(g);assert g['allow_source_image_release'] is True
    source_guard(observed,expected)
    assert proof['image_id']==export['image_id']==IMAGE
    assert proof['archive_bytes']==export['bytes'] and proof['archive_sha256']==export['sha256']
    for flag in ['all_layer_diff_ids_verified','all_regular_members_read_and_hashed',
                 'raw_OCI_blob_digests_verified','source_RootFS_diff_ids_matched']:
        assert proof[flag] is True
    assert saved['path']==DEST+'/docker-image.tar.gz'
    assert saved['before']==saved['after'] and saved['bytes']==export['bytes']
    assert isinstance(saved['before'],list) and len(saved['before'])==5
    assert all(type(x) is int for x in saved['before']) and saved['before'][2]==export['bytes']
    assert proof['source_deleted'] is False and proof['image_load_roundtrip_performed'] is False

def main(p,stream=None,output=None):
    stream=sys.stdin.buffer if stream is None else stream
    output=sys.stdout.buffer if output is None else output
    authority(p['authorization'])
    here=Path(__file__).parent
    assert set(p['source_pins'])=={'remote_job.py','memory_verify.py','verify_saved_image_layers_offline_oci.py','source-image.json'}
    for name,digest in p['source_pins'].items():
        assert hashlib.sha256(ordinary(here/name).read_bytes()).hexdigest()==digest
    expected=json.loads((here/'source-image.json').read_bytes())
    mode=p['mode'];assert mode in ('export','read_export','verify','release')
    if not ROOT.exists():ROOT.mkdir(mode=0o700)
    ordinary(ROOT)
    if mode=='export':
        before=inspect_image();source_guard(before,expected)
        assert shutil.disk_usage(ROOT).free>256*1024**2
        save('export-once.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),image_id=IMAGE,
             destination=DEST,automatic_retry=False,allow_source_image_release=p['authorization']['allow_source_image_release']))
        save('source-before.json',before)
        count=0;owned=None
        try:
            with (ROOT/'export.stderr.log').open('xb') as err:
                owned=subprocess.Popen(['docker','image','save',IMAGE],stdout=subprocess.PIPE,stderr=err)
                target=HashedOutput(output)
                with gzip.GzipFile(fileobj=target,mode='wb',compresslevel=1,mtime=0,filename='') as compressed:
                    while chunk:=owned.stdout.read(4*1024**2):compressed.write(chunk);count+=len(chunk)
                target.flush();rc=owned.wait();assert rc==0
            after=inspect_image();source_guard(after,expected);assert before==after
            receipt=dict(image_id=IMAGE,bytes=target.count,sha256=target.sha.hexdigest(),
                         raw_docker_save_bytes=count,source_identity_before_after_equal=True,
                         source_identity={k:before[k] for k in IDENTITY},
                         source_deleted=False,automatic_retry=False)
            save('source-after.json',after);save('export-result.json',receipt)
        except BaseException as e:
            if owned is not None and owned.poll() is None:owned.terminate();owned.wait()
            save('export-failure.json',dict(error=repr(e),source_deleted=False,automatic_retry=False));raise
        return
    export=read('export-result.json')
    if mode=='read_export':output.write((json.dumps(export)+'\n').encode());output.flush();return
    if mode=='verify':
        from memory_verify import verify_stream,required_available_RAM
        assert p['archive_bytes']==export['bytes'] and p['archive_sha256']==export['sha256']
        source_guard(inspect_image(),expected)
        mem={l.split(':')[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()}
        needed=required_available_RAM(export['bytes'])
        if mem['MemAvailable']<=needed:
            output.write((json.dumps(dict(ready=False,held='RAM admission',required=needed,available=mem['MemAvailable'],verify_attempt_used=False))+'\n').encode());output.flush();return
        save('verify-once.json',dict(image_id=IMAGE,archive_bytes=export['bytes'],required_available_RAM=needed,automatic_retry=False))
        output.write(b'{"ready":true}\n');output.flush()
        try:
            proof=verify_stream(stream,archive_bytes=export['bytes'],archive_sha256=export['sha256'],
                image_id=IMAGE,expected_diff_ids=expected['RootFS']['Layers'],original_verifier=here/'verify_saved_image_layers_offline_oci.py')
            source_guard(inspect_image(),expected)
            save('verified-OCI-and-member-readback.json',proof)
            output.write((json.dumps(proof)+'\n').encode());output.flush()
        except BaseException as e:
            save('verify-failure.json',dict(error=repr(e),source_deleted=False,automatic_retry=False));raise
        return
    proof=read('verified-OCI-and-member-readback.json')
    release_guard(p['authorization'],export,proof,inspect_image(),expected,p['saved_transport'])
    all_before=set(subprocess.check_output(['docker','image','ls','-aq','--no-trunc'],text=True).splitlines())
    assert PROTECTED<=all_before and IMAGE in all_before
    save('release-once.json',dict(image_id=IMAGE,archive_sha256=proof['archive_sha256'],
         saved_transport=p['saved_transport'],source_release_explicitly_approved=True,automatic_retry=False))
    before_free=shutil.disk_usage(ROOT).free
    # No force and no parent pruning: Docker refuses any newly acquired references.
    result=subprocess.run(['docker','image','rm','--no-prune',IMAGE],capture_output=True,text=True)
    all_after=set(subprocess.check_output(['docker','image','ls','-aq','--no-trunc'],text=True).splitlines())
    record=dict(exit=result.returncode,stdout=result.stdout,stderr=result.stderr,
                before_free_bytes=before_free,after_free_bytes=shutil.disk_usage(ROOT).free,
                only_requested_image_removed=all_after==all_before-{IMAGE},
                protected_images_retained=PROTECTED<=all_after,automatic_retry=False)
    save('release-result.json',record)
    assert result.returncode==0 and record['only_requested_image_removed'] and record['protected_images_retained']
    output.write((json.dumps(record)+'\n').encode());output.flush()
