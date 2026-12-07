"""Prefetched archive reuse identity controls; no cloud/task mutation."""
import copy
import json
import os
from pathlib import Path
import tempfile

from collect_outputs import TASK_ID,sha,validated_prefetch

HERE = Path(__file__).resolve().parent
checks={}
with tempfile.TemporaryDirectory(dir='/Volumes/Data/test/recover-before-fuse/monitor-tmp') as tmp:
    root=Path(tmp).resolve()
    source=root/'replay-rank0';source.write_bytes(b'registered finite transport fixture')
    row=dict(uri='http://10.100.34.118:8081/fixture',hash=sha(source),content_size=source.stat().st_size)
    registry={'replay-rank0':row}
    proof=dict(task_id=TASK_ID,submission_sha256='a'*64,collector_sha256='b'*64,
               registered_artifacts=registry,downloads={'replay-rank0':dict(bytes=row['content_size'],sha256=row['hash'])},
               selected_rank_archives_full_byte_readback_complete=True,terminal_collection=False,scientific_acceptance=False)
    path=root/'prefetch.json'
    def save(value):path.write_text(json.dumps(value))
    save(proof)
    sources,evidence=validated_prefetch(root,registry,'a'*64,'b'*64)
    assert sources=={'replay-rank0':source} and evidence['sha256']==sha(path)
    final=root/'final';final.mkdir();os.link(source,final/'replay-rank0')
    assert source.stat().st_ino==(final/'replay-rank0').stat().st_ino
    assert sha(source)==sha(final/'replay-rank0')==row['hash']
    checks['exact_byte_identity_and_no_duplicate_large_allocation']=True
    mutations={
      'wrong_task':lambda p:p.__setitem__('task_id','other'),
      'wrong_submission':lambda p:p.__setitem__('submission_sha256','0'*64),
      'wrong_prefetch_collector':lambda p:p.__setitem__('collector_sha256','0'*64),
      'incomplete_readback':lambda p:p.__setitem__('selected_rank_archives_full_byte_readback_complete',False),
      'premature_acceptance':lambda p:p.__setitem__('scientific_acceptance',True),
      'missing_archive_receipt':lambda p:p['downloads'].clear(),
      'changed_registered_URL':lambda p:p['registered_artifacts']['replay-rank0'].__setitem__('uri','http://other/fixture'),
    }
    for label,mutate in mutations.items():
        changed=copy.deepcopy(proof);mutate(changed);save(changed)
        try:validated_prefetch(root,registry,'a'*64,'b'*64)
        except AssertionError:checks[label]=True
        else:raise AssertionError(label)
    save(proof)
    source.write_bytes(b'corrupt')
    try:validated_prefetch(root,registry,'a'*64,'b'*64)
    except AssertionError:checks['changed_archive_bytes']=True
    else:raise AssertionError('changed_archive_bytes')
report=dict(passed=True,checks=checks,collector_sha256=sha(HERE/'collect_outputs.py'),
            scope='Finite local identity controls; no actual terminal collection or scientific acceptance',
            scientific_acceptance=False)
(HERE/'prefetch-reuse-controls.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
