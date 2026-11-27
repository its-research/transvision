"""Read back the three sequential reviews and every referenced rank receipt."""
import io
import json
import subprocess
import tarfile
from pathlib import Path

from stage_roundoff_216 import REMOTE, ROOT, SSH, digest
from prepare_control_census import save_once


def collect():
    names=['inputs/stage.json','result/terminal.json']
    for n in (53,75,78):
        names.extend(f'result/unit{n}/'+name for name in ['roundoff-review.json',*(f'rank-{i}-result.json' for i in range(8))])
    raw=subprocess.check_output([*SSH, f'cd {REMOTE} && tar -czf - '+ ' '.join(names)])
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as ar:
        assert sorted(ar.getnames())==sorted(names)
        blobs={f:ar.extractfile(f).read() for f in names}
    summary=json.loads(blobs['result/terminal.json'])
    stage=blobs['inputs/stage.json']
    assert digest(stage)==summary['stage_sha']
    assert summary['launcher_sha']==digest((ROOT/'launch_roundoff_216.py').read_bytes())
    assert [record['unit'] for record in summary['units']]==[53,75,78]
    out=ROOT/'roundoff-216-readbacks'
    for row,ref in zip(json.loads(stage)['units'],summary['units'],strict=True):
        n=row['unit'];base=f'result/unit{n}/';data=blobs[base+'roundoff-review.json'];r=json.loads(data)
        assert n==ref['unit']==r['unit'] and digest(data)==ref['sha256']
        assert r['stage_sha']==summary['stage_sha'] and r['program_sha']==digest((ROOT/'roundoff_216.py').read_bytes())
        assert r['database_sha256']==row['database']['sha256'] and r['prior_sha']==row['prior_sha']
        assert r['counts']['ci_steps']==row['steps'] and r['counts']['histories']==row['histories']
        results=[]
        for i in range(8):
            b=blobs[base+f'rank-{i}-result.json'];doc=json.loads(b)
            assert r['rank_receipts'][str(i)]==digest(b) and doc['rank']==i
            results.append(doc)
        assert len({d['pid'] for d in results})==8 and r['workers']==8
        assert all(sum(d['counts'][k] for d in results)==v for k,v in r['counts'].items())
        assert r['within_registered_tolerance']==ref['within_registered_tolerance']==all(r['counts'][key]==0 for key in
               ('archive_outside_tolerance','intermediate_outside_tolerance','nonpositive_or_branch_disagreement'))
        print(n,r['counts'],r['prior_nonbitwise_count_reproduced'],flush=True)
    for name,data in blobs.items():
        dest=out/Path(name).relative_to(name.split('/')[0]);dest.parent.mkdir(exist_ok=True,parents=True)
        save_once(dest,data)
    print(out/'terminal.json')

if __name__=='__main__':collect()
