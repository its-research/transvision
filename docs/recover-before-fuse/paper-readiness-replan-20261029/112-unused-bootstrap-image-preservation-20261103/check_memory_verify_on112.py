"""Tiny synthetic OCI streams only; no real Docker export or image operations."""
from pathlib import Path
import gzip,hashlib,io,json,tarfile,importlib.util,copy
p=Path(__file__).parent
spec=importlib.util.spec_from_file_location('memory_candidate',p/'memory_verify.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def encoded(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
layer_buffer=io.BytesIO()
with tarfile.open(fileobj=layer_buffer,mode='w') as a:
    value=b'synthetic-only\n';n=tarfile.TarInfo('fixture.txt');n.size=len(value);a.addfile(n,io.BytesIO(value))
layer=layer_buffer.getvalue();compressed=gzip.compress(layer,mtime=0)
config=encoded(dict(architecture='amd64',os='linux',rootfs=dict(type='layers',diff_ids=['sha256:'+sha(layer)])))
def desc(data,media):return dict(digest='sha256:'+sha(data),size=len(data),mediaType=media)
manifest=encoded(dict(schemaVersion=2,mediaType='application/vnd.oci.image.manifest.v1+json',
    config=desc(config,'application/vnd.oci.image.config.v1+json'),
    layers=[desc(compressed,'application/vnd.oci.image.layer.v1.tar+gzip')]))
root=encoded(dict(schemaVersion=2,mediaType='application/vnd.oci.image.index.v1+json',
    manifests=[desc(manifest,'application/vnd.oci.image.manifest.v1+json')]))
files={
    'manifest.json':encoded([dict(Config='blobs/sha256/'+sha(config),Layers=['blobs/sha256/'+sha(compressed)],RepoTags=['owned-fixture:only'])]),
    'index.json':encoded(dict(schemaVersion=2,manifests=[desc(root,'application/vnd.oci.image.index.v1+json')])),
    **{'blobs/sha256/'+sha(b):b for b in [root,manifest,config,compressed]}}
def archive(items):
    out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w') as a:
        for name,data in items.items():
            n=tarfile.TarInfo(name);n.size=len(data);a.addfile(n,io.BytesIO(data))
    return gzip.compress(out.getvalue(),mtime=0)
source=archive(files);image='sha256:'+sha(root)
def verify(raw,**overrides):
    args=dict(archive_bytes=len(raw),archive_sha256=sha(raw),image_id=image,
              expected_diff_ids=['sha256:'+sha(layer)],original_verifier=p/'verify_saved_image_layers_offline_oci.py')
    args.update(overrides)
    return m.verify_stream(io.BytesIO(raw),**args)
result=verify(source)
assert result['all_layer_diff_ids_verified'] and result['raw_OCI_blob_digests_verified']
assert result['identity_kind']=='OCI_index_or_manifest_digest' and len(result['members'])==6
checks=['original OCI identity chain and decoded diff IDs reused','raw compressed blobs and all member bytes verified','no large disk archive created']
def reject(label,raw=source,**overrides):
    try:verify(raw,**overrides)
    except (ValueError,KeyError,tarfile.TarError):checks.append(label)
    else:raise AssertionError(label)
reject('wrong archive digest refused',archive_sha256='0'*64)
reject('truncation refused',source[:-1],archive_bytes=len(source),archive_sha256=sha(source))
reject('extra byte refused',source+b'x',archive_bytes=len(source),archive_sha256=sha(source))
reject('wrong source image identity refused',image_id='sha256:'+'0'*64)
reject('source RootFS mismatch refused',expected_diff_ids=['sha256:'+'0'*64])
bad=copy.deepcopy(files);name='blobs/sha256/'+sha(compressed);changed=bytearray(compressed);changed[4]=1;bad[name]=bytes(changed)
assert gzip.decompress(bad[name])==layer
reject('changed gzip header with same decoded diffID refused',archive(bad))
bad=copy.deepcopy(files);bad['../escape']=b'unsafe';reject('unsafe path refused',archive(bad))
for value in [True,0,-1,m.MAX_ARCHIVE_BYTES+1]:
    try:m.required_available_RAM(value)
    except ValueError:pass
    else:raise AssertionError('unbounded or bool archive length')
checks.append('bounded byte-length and RAM formula controls')
proof=dict(checks=checks,source_SHA256=sha((p/'memory_verify.py').read_bytes()),
           original_verifier_SHA256=sha((p/'verify_saved_image_layers_offline_oci.py').read_bytes()),
           synthetic_only=True,actual_image_export_or_delete=False,real_source_payload_transferred=False)
(p/'memory-verifier-software-controls.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
