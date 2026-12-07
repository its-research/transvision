"""Small Linux-only restoration controls; never use real runtime destinations."""
import io,json,os,tarfile,tempfile,time,hashlib
from pathlib import Path
import safe_owned_runtime_restoration as r

results=[]
def archive(path,data=b'original',mode=0o644,name='opt/cooptrack/lib/probe',kind=None):
    with tarfile.open(path,'w:gz') as t:
        m=tarfile.TarInfo(name);m.uid=os.getuid();m.gid=os.getgid();m.mode=mode
        if kind=='symlink':m.type=tarfile.SYMTYPE;m.linkname='inside'
        else:m.size=len(data)
        t.addfile(m,None if kind else io.BytesIO(data))
def rejected(label,fn):
    try:fn()
    except (ValueError,FileNotFoundError):results.append(dict(control=label,passed=True));return
    raise AssertionError('unexpected acceptance: '+label)

started=time.time()
with tempfile.TemporaryDirectory(prefix='rbf-runtime-controls-') as tmp:
    p=Path(tmp);root=p/'root';root.mkdir();a=p/'a.tar.gz';b=p/'b.tar.gz'
    archive(a);archive(b);registry={};dups=[]
    _,ma=r.safe_runtime_members(a,registry,dups,root)
    _,mb=r.safe_runtime_members(b,registry,dups,root)
    assert len(dups)==1
    owned={};r.restore_verified_archive(a,ma,owned,root);r.restore_verified_archive(b,mb,owned,root)
    assert (root/'opt/cooptrack/lib/probe').read_bytes()==b'original'
    results.append(dict(control='same-attempt identical duplicate accepted',passed=True))
    rejected('unknown pre-existing equal bytes at pre-scan',lambda:r.safe_runtime_members(a,{},[],root))
    rejected('unknown pre-existing equal bytes at extraction',lambda:r.restore_verified_archive(a,ma,{},root))
    target=root/'opt/cooptrack/lib/probe';replacement=target.with_name('replacement')
    replacement.write_bytes(b'original');replacement.chmod(0o644);replacement.replace(target)
    rejected('replacement file with equal bytes is not owned',lambda:r.restore_verified_archive(b,mb,owned,root))
    owned={};target.unlink();r.restore_verified_archive(a,ma,owned,root)
    (root/'opt/cooptrack/lib/probe').write_bytes(b'tampered')
    rejected('owned content changed before duplicate extraction',lambda:r.restore_verified_archive(b,mb,owned,root))
    clean=p/'clean';clean.mkdir()
    for label,kwargs in [('different bytes',dict(data=b'changed')),('different mode',dict(mode=0o600)),('different type',dict(kind='symlink'))]:
        c=p/(label.replace(' ','_')+'.tar.gz');archive(c,**kwargs)
        registry={};r.safe_runtime_members(a,registry,[],clean)
        rejected(label,lambda:r.safe_runtime_members(c,registry,[],clean))
    c=p/'traversal.tar.gz';archive(c,name='opt/cooptrack/../escape')
    rejected('path traversal',lambda:r.safe_runtime_members(c,{},[],clean))
    (clean/'opt').mkdir();(clean/'opt/cooptrack').symlink_to(root/'opt/cooptrack',target_is_directory=True)
    rejected('existing symlink parent',lambda:r.safe_runtime_members(a,{},[],clean))
report=dict(passed=True,controls=results,elapsed_seconds=time.time()-started,
    candidate_sha256=hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest(),
    boundary='synthetic Linux files only; no frozen archive extraction, model, GPU, or live task modification')
Path('owned-runtime-controls-result.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
