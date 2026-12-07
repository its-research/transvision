"""Synthetic grants and snapshots only. Never export, release or inspect Docker."""
from pathlib import Path
import importlib.util,copy,io,hashlib,json,ast,tempfile
p=Path(__file__).parent
def load(name):
    spec=importlib.util.spec_from_file_location(name,p/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
m=load('remote_job');driver=load('preserve_once')
compile(driver.BOOT,'SSH-bootstrap','exec')
g=dict(approved=True,scope='unused_bootstrap_image_preserve_verify_release_once',image_id=m.IMAGE,
       source_host='lbin@10.100.35.112',destination=m.DEST,maximum_export_attempts=1,
       allow_source_image_release=True,automatic_retry=False,Mac_hash_or_verification_allowed=False)
checks=[]
for validator in (m.authority,driver.authority):
    validator(g)
    for k,v in [('approved',False),('scope','old855-preservation'),('image_id',next(iter(m.PROTECTED))),
                ('source_host','other-host'),('destination','/tmp/elsewhere'),
                ('maximum_export_attempts',True),('maximum_export_attempts',2),
                ('allow_source_image_release','true'),('automatic_retry',True),
                ('Mac_hash_or_verification_allowed',True)]:
        bad=dict(g);bad[k]=v
        try:validator(bad)
        except AssertionError:pass
        else:raise AssertionError(k)
checks.append('local and remote exact authority gates reject widened scopes')
expected=json.loads((p/'source-image.json').read_bytes())
observed={k:expected[k] for k in m.IDENTITY};observed['container_references']=[]
m.source_guard(observed,expected)
for field,value in [('container_references',['new-container']),('Id',next(iter(m.PROTECTED))),('RepoTags',['new-tag'])]:
    bad=copy.deepcopy(observed);bad[field]=value
    try:m.source_guard(bad,expected)
    except AssertionError:pass
    else:raise AssertionError(field)
checks.append('new references, changed image and changed tag refused')
export=dict(image_id=m.IMAGE,bytes=10,sha256='a'*64)
proof=dict(image_id=m.IMAGE,archive_bytes=10,archive_sha256='a'*64,
           all_layer_diff_ids_verified=True,all_regular_members_read_and_hashed=True,
           raw_OCI_blob_digests_verified=True,source_RootFS_diff_ids_matched=True,
           source_deleted=False,image_load_roundtrip_performed=False)
saved=dict(path=m.DEST+'/docker-image.tar.gz',bytes=10,before=[1,2,10,4,5],after=[1,2,10,4,5])
m.release_guard(g,export,proof,observed,expected,saved)
cases=[]
for key in ['all_layer_diff_ids_verified','all_regular_members_read_and_hashed','raw_OCI_blob_digests_verified','source_RootFS_diff_ids_matched']:
    q=dict(proof);q[key]=False;cases.append((g,q,saved))
q=dict(g);q['allow_source_image_release']=False;cases.append((q,proof,saved))
q=dict(proof);q['archive_sha256']='b'*64;cases.append((g,q,saved))
q=copy.deepcopy(saved);q['after'][1]=999;cases.append((g,proof,q))
q=dict(saved);q['path']='/tmp/wrong';cases.append((g,proof,q))
for grant,value,transport in cases:
    try:m.release_guard(grant,export,value,observed,expected,transport)
    except AssertionError:pass
    else:raise AssertionError('missing release gate')
checks.append('release requires all integrity flags, exact saved file and explicit release permission')
target=io.BytesIO();writer=m.HashedOutput(target,3);writer.write(b'abc')
assert writer.sha.hexdigest()==hashlib.sha256(b'abc').hexdigest() and writer.count==3
try:writer.write(b'x')
except ValueError:pass
else:raise AssertionError('export ceiling')
assert target.getvalue()==b'abc'
checks.append('export SHA and byte ceiling checked before excess write')
tree=ast.parse((p/'remote_job.py').read_bytes())
commands=[n.args[0] for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
          and n.func.attr=='run' and n.args and isinstance(n.args[0],ast.List)]
release=next(n for n in commands if any(isinstance(x,ast.Constant) and x.value=='rm' for x in n.elts))
assert ast.dump(release,include_attributes=False)==ast.dump(ast.parse("['docker','image','rm','--no-prune',IMAGE]",mode='eval').body,include_attributes=False)
checks.append('only exact image rm without force or parent pruning')
for name,digest in driver.PINS.items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest
assert not any(isinstance(n,(ast.Import,ast.ImportFrom)) and any(a.name in ('hashlib','tarfile','numpy') for a in n.names) for n in ast.parse((p/'preserve_once.py').read_bytes()).body)
checks.append('all remote sources pinned and Mac driver has no hashing or archive computation')
oldroot=m.ROOT;m.ROOT=Path(tempfile.mkdtemp(prefix='rbf-owned-image-controls-'))/'not-created'
try:
    bad=dict(g);bad['approved']=False
    try:m.main(dict(authorization=bad),io.BytesIO(),io.BytesIO())
    except AssertionError:pass
    else:raise AssertionError('main accepted missing real authorization')
    assert not m.ROOT.exists()
    checks.append('unauthorized main rejected before any attempt directory')
    m.ROOT.mkdir()
    import memory_verify as memory
    oldinspect,oldread,oldneeded=m.inspect_image,m.read,memory.required_available_RAM
    try:
        m.inspect_image=lambda:copy.deepcopy(observed)
        m.read=lambda _:dict(image_id=m.IMAGE,bytes=32*1024**3,sha256='a'*64)
        memory.required_available_RAM=lambda _:10**30
        outstream=io.BytesIO()
        m.main(dict(authorization=g,source_pins=driver.PINS,mode='verify',archive_bytes=32*1024**3,archive_sha256='a'*64),io.BytesIO(),outstream)
        held=json.loads(outstream.getvalue());assert held['ready'] is False and held['verify_attempt_used'] is False
        assert not any(m.ROOT.iterdir())
        checks.append('capacity hold emits handshake before reading bytes or using once')
    finally:m.inspect_image,m.read,memory.required_available_RAM=oldinspect,oldread,oldneeded
finally:m.ROOT=oldroot
out=dict(checks=checks,source_SHA256={name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in ['remote_job.py','preserve_once.py','memory_verify.py']},
         synthetic_grants_only=True,actual_authorization_received=False,
         actual_Docker_inspect_export_release_or_real_payload_called=False,
         main_control_branches_called_with_synthetic_inputs_and_mock_image_observation=True)
(p/'controller-software-controls.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
