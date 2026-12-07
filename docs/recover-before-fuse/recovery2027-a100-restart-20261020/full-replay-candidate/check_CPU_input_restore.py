"""Indexed input restore identity and preservation controls."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile

from restore_CPU_inputs import restore,sha

HERE=Path(__file__).resolve().parent
checks={}
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp).resolve()
    def wire(values):
        out=io.BytesIO()
        with tarfile.open(fileobj=out,mode='w:gz') as archive:
            for name,payload,link in values:
                info=tarfile.TarInfo(name)
                if link:info.type,info.linkname=tarfile.SYMTYPE,'/tmp/outside'
                else:info.size=len(payload)
                archive.addfile(info,io.BytesIO(payload))
        return out.getvalue()
    values=[('cache-v2/frames/one',b'first input',False),('cache-v2/manifest.json',b'{}',False)]
    raw=wire(values)
    rows=[dict(member=n,relative_path='artifacts/cache/'+n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
          for n,b,_ in values]
    def run(data,rows=rows,*,where):
        return restore(io.BytesIO(data),rows,namespace=where,archive_bytes=len(data),
                       archive_sha256=hashlib.sha256(data).hexdigest())
    positive=root/'positive';positive.mkdir();result=run(raw,where=positive)
    assert result['all_archive_and_member_bytes_verified'] is True and result['scientific_acceptance'] is False
    inode=(positive/rows[0]['relative_path']).stat().st_ino
    assert run(raw,where=positive)==result
    assert (positive/rows[0]['relative_path']).stat().st_ino==inode
    checks['full_bytes_and_identical_existing_reuse']=True
    tests={
      'duplicate':values+[values[0]],
      'traversal':[('cache-v2/../outside',b'x',False)],
      'symlink':[('cache-v2/frames/one',b'',True)],
      'missing_member':values[:-1],
      'wrong_payload':[(values[0][0],b'changed!!!',False),values[1]],
    }
    for label,entries in tests.items():
        target=root/label;target.mkdir()
        try:run(wire(entries),where=target)
        except (AssertionError,ValueError,tarfile.TarError):checks[label]=True
        else:raise AssertionError(label)
    existing=positive/rows[0]['relative_path'];existing.write_bytes(b'keep failed prior input')
    try:run(raw,where=positive)
    except AssertionError:checks['existing_different_file_preserved']=True
    else:raise AssertionError('existing_different_file_preserved')
    assert existing.read_bytes()==b'keep failed prior input'
    target=root/'bad_hash';target.mkdir();altered=copy.deepcopy(rows);altered[0]['sha256']='0'*64
    try:run(raw,altered,where=target)
    except AssertionError:checks['member_hash_failure_preserves_partial']=True
    else:raise AssertionError('member_hash_failure_preserves_partial')
    assert (target/(altered[0]['relative_path']+'.CPU-restore.partial')).exists()
    target=root/'outer_hash';target.mkdir()
    try:restore(io.BytesIO(raw),rows,namespace=target,archive_bytes=len(raw),archive_sha256='0'*64)
    except AssertionError:checks['whole_asset_hash_required']=True
    else:raise AssertionError('whole_asset_hash_required')
report=dict(passed=True,checks=checks,receiver_sha256=sha(HERE/'restore_CPU_inputs.py'),
            scope='Finite archive/namespace transport only',remote_environment_admitted=False,scientific_acceptance=False)
(HERE/'CPU-input-restore-controls.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
